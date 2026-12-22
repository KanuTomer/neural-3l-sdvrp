"""Builds many routes at once, one customer at a time, for training the neural route builder.

B instances are solved side by side, each K times ("rollouts"). All state is held in tensors
of shape [B, K, ...], so one step moves B*K trucks together on the GPU.

One step, for each rollout:
  * action 0: the truck goes home; the next customer starts a new truck.
  * action c: serve customer c. If c's boxes don't fit in the truck, it goes home first and c
    starts a new truck. This is the rule of baseline C's decoder, so with the packer as the
    loading check, an order gives exactly the same trucks here as there.
RouteSimulator makes whole deliveries only: a customer can be chosen once, with all its boxes.

SplitSimulator (stage 3) also allows split delivery. If c's boxes don't all fit, the truck takes
the ones that do, by the rule of split.py (from the largest down, keep each one that fits), and c
stays on the list with the rest, for another truck. To avoid a split, choose 0 first and then c.

Whether the boxes fit is answered by a swappable loading check:
  MLPCheck     tiny network on running totals; fastest
  FitNetCheck  attention network on the truck's boxes; more accurate, slower
  PackerCheck  the real packer, on the CPU; used for every result that is reported
The two networks are guesses: a truck they accept may be one the packer rejects. They are for
training only. SplitMLPCheck and SplitPackerCheck are the two checks for SplitSimulator.
"""
from __future__ import annotations

import math
from concurrent.futures import Executor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from routing3l.fit_mlp import running_features
from routing3l.fit_model import FitNet
from routing3l.instances import BOXES_PER_CUSTOMER, GRID, Instance
from routing3l.packer import Rules, pack_route
from routing3l.predict_decoder import VOL_CAP, MLPPredictor
from routing3l.solution import Stop, route_stops
from routing3l.split import SplitDecoder

MAX_TRUCK_BOXES = 96  # longest truck in the fit predictors' training data


def add_totals(totals: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
    """Running totals [..., 14] of a load after adding `new`: most add up, the largest sides take the maximum."""
    out = totals + new
    top = MLPPredictor.MAXS
    out[..., top] = torch.maximum(totals.expand_as(out)[..., top], new.expand_as(out)[..., top])
    out[..., 1] = out[..., 0] ** 2
    return out


class InstanceBatch:
    """Instances with the same number of customers, as tensors. Index 0 is the depot."""

    def __init__(self, instances: list[dict[str, Any]], device: str | torch.device = "cpu") -> None:
        self.instances = [Instance(d) for d in instances]
        self.device = torch.device(device)
        self.B, self.N = len(instances), len(self.instances[0].customer_ids)
        xy = np.zeros((self.B, self.N + 1, 2), dtype=np.float32)
        # Stage 5d: each problem's own truck, sides sorted largest-first, for the box features.
        self.truck = np.array([sorted((i.container[k] for k in "LWH"), reverse=True) for i in self.instances],
                              dtype=np.float32)
        tables = any(i.table is not None for i in self.instances)
        dist = np.zeros((self.B, self.N + 1, self.N + 1)) if tables else None
        slots = max([BOXES_PER_CUSTOMER[1]] + [len(own) for inst in self.instances for own in inst.boxes.values()])
        boxes = np.zeros((self.B, self.N + 1, slots, 3), dtype=np.int16)
        for b, inst in enumerate(self.instances):
            if inst.customer_ids != list(range(1, self.N + 1)):
                raise ValueError("every instance in a batch needs customers numbered 1..N, with the same N")
            xy[b] = [inst.depot_xy] + [inst.xy[c] for c in inst.customer_ids]
            if dist is not None:
                xy[b], dist[b] = _map(inst, xy[b])
            for c in inst.customer_ids:
                for j, box in enumerate(inst.boxes[c]):  # mm, rounded as in the fit predictors' training data
                    boxes[b, c, j] = [round(box[k]) for k in ("length", "width", "height")]
        totals = running_features(boxes, self.truck[:, None, None])[:, :, -1]  # each customer's own totals, [B, N+1, 14]
        self.xy = torch.as_tensor(xy, device=self.device)
        # Distances between sites in map units, or None: then they are straight lines between xy.
        self.dist = None if dist is None else torch.as_tensor(dist, device=self.device)
        self.boxes = torch.as_tensor(boxes, device=self.device)
        self.nbox = (self.boxes[..., 0] > 0).sum(-1)
        self.totals = torch.as_tensor(totals, device=self.device)
        self.volume = self.totals[..., 0]  # fraction of the truck


    def add_split_data(self) -> None:
        """Each box's own totals, from the largest box down (the order in which a truck tries them)."""
        B, N, S, _ = self.boxes.shape
        self.box_ids = [[[]] + [[b["box_id"] for b in inst.boxes[c]] for c in inst.customer_ids] for inst in self.instances]
        volume = np.zeros((B, N, S))
        for b, inst in enumerate(self.instances):
            for c in inst.customer_ids:
                volume[b, c, : len(inst.boxes[c])] = [x["length"] * x["width"] * x["height"] for x in inst.boxes[c]]
        self.slot = np.argsort(-volume, axis=-1, kind="stable")  # [B, N+1, S]: which box is the j-th largest
        dims = np.take_along_axis(self.boxes.cpu().numpy(), self.slot[..., None], axis=2)
        self.box_totals = torch.as_tensor(running_features(dims[..., None, :], self.truck[:, None, None, None])[..., 0, :],
                                          device=self.device)
        self.has_box = torch.as_tensor(dims[..., 0] > 0, device=self.device)


def _map(inst: Instance, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Positions and distances of one problem, on the same 0..GRID map as generated problems.

    A problem with a distance table (published problems) has positions recovered from it by MDS, in
    the table's units. They are shifted to start at 0 and scaled so the larger side spans GRID, and
    the table is scaled by the same factor. A problem without a table gets straight-line distances.
    """
    sites = [0] + inst.customer_ids
    if inst.table is None:
        return xy, np.hypot(*(xy[:, None] - xy[None, :]).transpose(2, 0, 1)).astype(np.float64)
    lo = xy.min(0)
    scale = GRID / max(float((xy.max(0) - lo).max()), 1e-9)
    table = np.asarray(inst.table, dtype=np.float64)[np.ix_(sites, sites)]
    return ((xy - lo) * scale).astype(np.float32), table * scale


class RouteSimulator:
    def __init__(self, batch: InstanceBatch, rollouts: int, check: "LoadCheck") -> None:
        self.batch, self.K, self.check = batch, rollouts, check
        shape, dev = (batch.B, rollouts), batch.device
        self._b = torch.arange(batch.B, device=dev)[:, None].expand(shape)
        self._k = torch.arange(rollouts, device=dev)[None, :].expand(shape)
        self.served = torch.zeros((*shape, batch.N + 1), dtype=torch.bool, device=dev)
        self.served[..., 0] = True
        self.position = torch.zeros(shape, dtype=torch.long, device=dev)    # 0 = at the depot
        self.totals = torch.zeros((*shape, batch.totals.shape[-1]), device=dev)  # running totals of the load
        self.load_count = torch.zeros(shape, dtype=torch.long, device=dev)  # customers on the truck
        self.trucks = torch.zeros(shape, dtype=torch.long, device=dev)
        self.distance = torch.zeros(shape, dtype=torch.float64, device=dev)
        self._log: list[tuple[torch.Tensor, torch.Tensor]] = []             # (customer, truck number) per step
        check.start(batch, rollouts)

    @property
    def finished(self) -> torch.Tensor:
        return self.served.all(-1)

    def allowed(self) -> torch.Tensor:
        """[B, K, N+1]: customers not served yet. Going home is allowed unless the truck is empty.
        A finished rollout can only "go home", which does nothing."""
        ok = ~self.served
        ok[..., 0] = (self.load_count > 0) | self.finished
        return ok

    def _leg(self, start: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
        if self.batch.dist is not None:  # a distance table (stage 5d)
            return self.batch.dist[self._b, start, end]
        a, b = self.batch.xy[self._b, start].double(), self.batch.xy[self._b, end].double()
        return (a - b).norm(dim=-1)

    def step(self, action: torch.Tensor) -> None:
        """action [B, K]: a customer (1..N), or 0 to go home. Must be allowed()."""
        going = action > 0
        loaded = self.load_count > 0
        ask = going & loaded  # one customer always fits an empty truck
        fits = self.check.fits(action, ask)
        goes_home = loaded & ~(going & fits)
        starts = going & (goes_home | ~loaded)
        self._drive(action, going, goes_home, starts)

        self.check.load(action, goes_home)
        keep = ~goes_home
        self.load_count = self.load_count * keep + going
        self.totals = add_totals(self.totals * keep[..., None], self.batch.totals[self._b, action])
        self.trucks += starts
        self.position = action
        self.served[self._b, self._k, action] = True
        self._log.append((action, self.trucks.clone()))

        self._last_trip(action, going)

    def _drive(self, action: torch.Tensor, going: torch.Tensor, goes_home: torch.Tensor, starts: torch.Tensor) -> None:
        depot = torch.zeros_like(action)
        self.distance += torch.where(goes_home, self._leg(self.position, depot), 0.0)
        leg = self._leg(torch.where(starts, depot, self.position), action)
        self.distance += torch.where(going, leg, 0.0)

    def _last_trip(self, action: torch.Tensor, going: torch.Tensor) -> None:
        """The last truck drives home as soon as everyone is served."""
        last = going & self.finished
        self.distance += torch.where(last, self._leg(action, torch.zeros_like(action)), 0.0)
        self.load_count = torch.where(last, 0, self.load_count)

    def routes(self) -> list[list[list[list[int]]]]:
        """routes()[b][k] = list of trucks, each a list of customers in visiting order."""
        actions = torch.stack([a for a, _ in self._log], -1).cpu().numpy()
        trucks = torch.stack([t for _, t in self._log], -1).cpu().numpy()
        out = []
        for b in range(self.batch.B):
            row = []
            for k in range(self.K):
                solution: list[list[int]] = [[] for _ in range(trucks[b, k, -1])]
                for c, t in zip(actions[b, k].tolist(), trucks[b, k].tolist()):
                    if c:
                        solution[t - 1].append(c)
                row.append(solution)
            out.append(row)
        return out


class SplitSimulator(RouteSimulator):
    """Trucks may take part of an order. left[b, k, c, j]: is customer c's j-th largest box still waiting?"""

    def __init__(self, batch: InstanceBatch, rollouts: int, check: "SplitMLPCheck | SplitPackerCheck") -> None:
        batch.add_split_data()
        super().__init__(batch, rollouts, check)
        shape = (batch.B, rollouts)
        self.left = batch.has_box[:, None].expand(*shape, -1, -1).clone()
        self.left_totals = batch.totals[:, None].expand(*shape, -1, -1).clone()  # running totals of the waiting boxes
        self.visited = torch.zeros((*shape, batch.N + 1), dtype=torch.bool, device=batch.device)  # by the current truck
        self._taken: list[torch.Tensor] = []

    def allowed(self) -> torch.Tensor:
        """As for whole orders, but a truck can't visit the same customer twice (it took all that fits)."""
        ok = ~(self.served | self.visited)
        ok[..., 0] = (self.load_count > 0) | self.finished
        return ok

    def step(self, action: torch.Tensor) -> None:
        b, k, going, loaded = self._b, self._k, action > 0, self.load_count > 0
        waiting = self.left[b, k, action]
        part = self.check.part(action, waiting, going & loaded)  # what the truck can still take
        goes_home = loaded & ~(going & part.any(-1))
        starts = going & (goes_home | ~loaded)
        taken = torch.where((going & loaded & ~goes_home)[..., None], part, waiting)  # an empty truck takes everything
        self._drive(action, going, goes_home, starts)

        self.check.load(action, taken, goes_home)
        keep = ~goes_home
        own = self.batch.box_totals[b, action]
        self.load_count = self.load_count * keep + going
        self.totals = add_totals(self.totals * keep[..., None], sum_totals(own, taken))
        self.left[b, k, action] = waiting & ~taken
        self.left_totals[b, k, action] = sum_totals(own, waiting & ~taken)
        self.visited &= keep[..., None]
        self.visited[b, k, action] = True
        self.served = ~self.left.any(-1)
        self.trucks += starts
        self.position = action
        self._log.append((action, self.trucks.clone()))
        self._taken.append(taken)
        self._last_trip(action, going)

    def routes(self) -> list[list[list[list[Stop]]]]:
        """As for whole orders, with (customer, box ids) where a truck brings only part of the order."""
        whole = super().routes()
        taken = torch.stack(self._taken, 2).cpu().numpy()  # [B, K, steps, S]
        actions = torch.stack([a for a, _ in self._log], -1).cpu().numpy()
        for b, row in enumerate(whole):
            for k, solution in enumerate(row):
                stops = iter([stop_of(self.batch, b, int(c), taken[b, k, t]) for t, c in enumerate(actions[b, k]) if c])
                row[k] = [[next(stops) for _ in route] for route in solution]
        return whole


def sum_totals(boxes: torch.Tensor, chosen: torch.Tensor) -> torch.Tensor:
    """Running totals [..., 14] of the chosen boxes; boxes [..., S, 14] are each box's own totals."""
    x = boxes * chosen[..., None]
    out, top = x.sum(-2), MLPPredictor.MAXS
    out[..., top] = x[..., top].amax(-2)
    out[..., 1] = out[..., 0] ** 2
    return out


def stop_of(batch: InstanceBatch, b: int, c: int, chosen: np.ndarray) -> Stop:
    """The stop (solution.py) where customer c gets its chosen boxes, given from the largest down."""
    ids = batch.box_ids[b][c]
    slots = sorted(batch.slot[b, c, chosen].tolist())
    return c if len(slots) == len(ids) else (c, tuple(ids[j] for j in slots))


class LoadCheck:
    """Keeps what each truck carries and answers whether one more customer fits."""

    def start(self, batch: InstanceBatch, rollouts: int) -> None:
        raise NotImplementedError

    def fits(self, customer: torch.Tensor, ask: torch.Tensor) -> torch.Tensor:
        """[B, K] bool: would the truck still close with this customer added? Only read where ask is True."""
        raise NotImplementedError

    def load(self, customer: torch.Tensor, goes_home: torch.Tensor) -> None:
        """Empty the trucks that went home, then load the customer (customer 0 has no boxes)."""
        raise NotImplementedError


class MLPCheck(LoadCheck):
    """The stage 1 tiny network. A truck is 14 running totals, so adding a customer is one sum and one max."""

    def __init__(self, path: str | Path = "results/fit_mlp.npz", tau: float = 0.5, device: str = "cpu") -> None:
        w = np.load(path)
        t = lambda k: torch.as_tensor(w[k], dtype=torch.float32, device=device)  # noqa: E731
        self.mean, self.std = t("mean"), t("std")
        self.layers = [(t(f"w{i}"), t(f"b{i}")) for i in range(1, int(w["n_layers"]) + 1)]
        self.tau = tau

    def start(self, batch: InstanceBatch, rollouts: int) -> None:
        self.batch = batch
        self._b = torch.arange(batch.B, device=batch.device)[:, None]
        self.totals = torch.zeros((batch.B, rollouts, batch.totals.shape[-1]), device=batch.device)

    def prob_of(self, totals: torch.Tensor) -> torch.Tensor:
        """P(a load with these running totals fits), [..., 14] -> [...]."""
        h = (totals - self.mean) / self.std
        for i, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if i < len(self.layers) - 1:
                h = torch.relu(h)
        return torch.sigmoid(h[..., 0]) * (totals[..., 0] <= VOL_CAP)

    def prob(self, customer: torch.Tensor) -> torch.Tensor:
        return self.prob_of(add_totals(self.totals, self.batch.totals[self._b, customer]))

    @torch.no_grad()
    def fits(self, customer: torch.Tensor, ask: torch.Tensor) -> torch.Tensor:
        return self.prob(customer) >= self.tau

    def load(self, customer: torch.Tensor, goes_home: torch.Tensor) -> None:
        self.totals = add_totals(self.totals * ~goes_home[..., None], self.batch.totals[self._b, customer])


class FitNetCheck(LoadCheck):
    """The stage 1 attention network. It reads every box on the truck again for each question."""

    def __init__(self, path: str | Path = "results/fit_model_small.pt", tau: float = 0.5, device: str = "cpu") -> None:
        ck = torch.load(path, map_location=device, weights_only=True)
        self.model = FitNet(ck["d_model"], ck["layers"]).to(device).eval()
        self.model.load_state_dict(ck["state_dict"])
        self.tau = tau

    def start(self, batch: InstanceBatch, rollouts: int) -> None:
        self.batch = batch
        shape = (batch.B, rollouts)
        self._b = torch.arange(batch.B, device=batch.device)[:, None].expand(shape)
        self.slots = batch.boxes.shape[2]
        # Spare slots at the end take the padding of the last customer added.
        self.boxes = torch.zeros((*shape, MAX_TRUCK_BOXES + self.slots, 3), dtype=torch.int16, device=batch.device)
        self.count = torch.zeros(shape, dtype=torch.long, device=batch.device)
        self.volume = torch.zeros(shape, device=batch.device)

    def _append(self, boxes: torch.Tensor, count: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
        at = count[..., None] + torch.arange(self.slots, device=boxes.device)
        return boxes.scatter(-2, at[..., None].expand(*at.shape, 3), new)

    @torch.no_grad()
    def prob(self, customer: torch.Tensor, ask: torch.Tensor) -> torch.Tensor:
        b = self._b
        total = self.count + self.batch.nbox[b, customer]
        ask = ask & (self.volume + self.batch.volume[b, customer] <= VOL_CAP) & (total <= MAX_TRUCK_BOXES)
        p = torch.zeros(ask.shape, device=ask.device)
        if ask.any():
            n = total[ask]
            T = int(n.max())
            dims = self._append(self.boxes[ask], self.count[ask], self.batch.boxes[b, customer][ask])[:, :T]
            logit = self.model(dims)
            p[ask] = torch.sigmoid(logit[torch.arange(len(n), device=n.device), n - 1])
        return p

    def fits(self, customer: torch.Tensor, ask: torch.Tensor) -> torch.Tensor:
        return self.prob(customer, ask) >= self.tau

    def load(self, customer: torch.Tensor, goes_home: torch.Tensor) -> None:
        b, keep = self._b, ~goes_home
        self.boxes *= keep[..., None, None]
        self.count, self.volume = self.count * keep, self.volume * keep
        self.boxes = self._append(self.boxes, self.count, self.batch.boxes[b, customer])
        self.count = self.count + self.batch.nbox[b, customer]
        self.volume = self.volume + self.batch.volume[b, customer]


def _packs(container: dict[str, float], stops: list[list[dict[str, Any]]], rules: Rules | None) -> bool:
    return pack_route(container, stops, rules)["feasible"]


class PackerCheck(LoadCheck):
    """The real packer, on the CPU. Answers are cached per route; a process pool shares out each step's questions."""

    def __init__(self, pool: Executor | None = None) -> None:
        self.pool = pool

    def start(self, batch: InstanceBatch, rollouts: int) -> None:
        self.batch = batch
        self.trucks: list[list[tuple[int, ...]]] = [[()] * rollouts for _ in range(batch.B)]
        self.cache: list[dict[tuple[int, ...], bool]] = [{} for _ in range(batch.B)]

    def fits(self, customer: torch.Tensor, ask: torch.Tensor) -> torch.Tensor:
        chosen = customer.tolist()
        asked = [(b, k, self.trucks[b][k] + (chosen[b][k],)) for b, k in ask.nonzero().tolist()]
        new = list({(b, route) for b, _, route in asked if route not in self.cache[b]})
        insts = [self.batch.instances[b] for b, _ in new]
        stops = [route_stops(inst, list(route)) for inst, (_, route) in zip(insts, new)]
        run = partial(self.pool.map, chunksize=16) if self.pool else map
        for (b, route), answer in zip(new, run(_packs, [i.container for i in insts], stops, [i.rules for i in insts])):
            self.cache[b][route] = answer
        out = torch.zeros(ask.shape, dtype=torch.bool)
        for b, k, route in asked:
            out[b, k] = self.cache[b][route]
        return out.to(ask.device)

    def load(self, customer: torch.Tensor, goes_home: torch.Tensor) -> None:
        for b, (row, home) in enumerate(zip(customer.tolist(), goes_home.tolist())):
            for k, c in enumerate(row):
                self.trucks[b][k] = (() if home[k] else self.trucks[b][k]) + ((c,) if c else ())


class SplitMLPCheck(MLPCheck):
    """The tiny network, choosing boxes one by one from the largest down."""

    def __init__(self, path: str | Path = "results/fit_mlp.npz", tau: float = 0.5, device: str = "cpu") -> None:
        super().__init__(path, tau, device)
        # The input scaling is folded into the first layer, and the volume^2 column kept apart.
        w, b = self.layers[0]
        first = (w / self.std[:, None]).T.contiguous()
        self.squared, self.offset = first[:, 1].clone(), b - first @ self.mean
        self.first = first.clone()
        self.first[:, 1] = 0.0
        self.rest = [(w.T.contiguous(), b) for w, b in self.layers[1:]]
        self.limit = math.log(tau / (1 - tau))
        self.is_max = torch.zeros(len(self.mean), dtype=torch.bool, device=device)
        self.is_max[MLPPredictor.MAXS] = True

    @torch.no_grad()
    def part(self, customer: torch.Tensor, waiting: torch.Tensor, ask: torch.Tensor) -> torch.Tensor:
        """[B, K, S] bool: the waiting boxes that can join the truck; all of them if they all fit."""
        own = self.batch.box_totals[self._b, customer]
        whole = self.prob_of(add_totals(self.totals, sum_totals(own, waiting))) >= self.tau
        load, part = self.totals, []
        for box, waits in zip(own.unbind(-2), waiting.unbind(-1)):
            more = torch.where(self.is_max, torch.maximum(load, box), load + box)
            fits = waits & self._says_fits(more)
            load = torch.where(fits[..., None], more, load)
            part.append(fits)
        return torch.where(whole[..., None], waiting, torch.stack(part, -1))

    def _says_fits(self, totals: torch.Tensor) -> torch.Tensor:
        """prob_of(totals) >= tau in fewer GPU calls. It ignores column 1 and squares the volume itself."""
        volume = totals[..., :1]
        h = F.linear(totals, self.first, self.offset) + volume * volume * self.squared
        for w, b in self.rest:
            h = F.linear(torch.relu(h), w, b)
        return (h[..., 0] >= self.limit) & (volume[..., 0] <= VOL_CAP)

    def load(self, customer: torch.Tensor, taken: torch.Tensor, goes_home: torch.Tensor) -> None:
        own = self.batch.box_totals[self._b, customer]
        self.totals = add_totals(self.totals * ~goes_home[..., None], sum_totals(own, taken))


def _parts(inst: Instance, asked: list[tuple[tuple[Stop, ...], Stop]], decoder: SplitDecoder | None = None) -> list[set[str]]:
    """For each (route, stop): the boxes of the stop that the truck takes, decided by the packer."""
    decoder, answers = decoder or SplitDecoder(inst), []
    for route, stop in asked:
        own = set(decoder.boxes(stop))
        part = own if decoder.fits([*route, stop]) else set(decoder.part(list(route), stop))
        # The rest must fit an empty truck by itself, or the truck takes nothing (as in SplitDecoder).
        rest = own - part
        cid = stop if isinstance(stop, int) else stop[0]
        answers.append(part if not rest or decoder.fits([decoder.stop(cid, rest)]) else set())
    return answers


class SplitPackerCheck:
    """The real packer. Answers are cached per route and stop; a process pool shares out the problems."""

    def __init__(self, pool: Executor | None = None) -> None:
        self.pool = pool

    def start(self, batch: InstanceBatch, rollouts: int) -> None:
        self.batch = batch
        self.trucks: list[list[tuple[Stop, ...]]] = [[()] * rollouts for _ in range(batch.B)]
        self.cache: list[dict[tuple, set[str]]] = [{} for _ in range(batch.B)]
        self.decoders = [None if self.pool else SplitDecoder(inst) for inst in batch.instances]

    def part(self, customer: torch.Tensor, waiting: torch.Tensor, ask: torch.Tensor) -> torch.Tensor:
        chosen, left = customer.tolist(), waiting.cpu().numpy()
        asked = [(b, k, (self.trucks[b][k], stop_of(self.batch, b, chosen[b][k], left[b, k])))
                 for b, k in ask.nonzero().tolist()]
        new: dict[int, dict[tuple, None]] = {}
        for b, _, question in asked:
            if question not in self.cache[b]:
                new.setdefault(b, {})[question] = None
        run = self.pool.map if self.pool else map
        for b, answers in zip(new, run(_parts, [self.batch.instances[b] for b in new], [list(q) for q in new.values()],
                                       [self.decoders[b] for b in new])):
            self.cache[b].update(zip(new[b], answers))
        out = np.zeros_like(left)
        for b, k, question in asked:
            part, c = self.cache[b][question], chosen[b][k]
            ids = self.batch.box_ids[b][c]
            out[b, k, : len(ids)] = [ids[j] in part for j in self.batch.slot[b, c, : len(ids)]]
        return torch.as_tensor(out, device=ask.device)

    def load(self, customer: torch.Tensor, taken: torch.Tensor, goes_home: torch.Tensor) -> None:
        taken_np = taken.cpu().numpy()
        for b, (row, home) in enumerate(zip(customer.tolist(), goes_home.tolist())):
            for k, c in enumerate(row):
                stop = (stop_of(self.batch, b, c, taken_np[b, k]),) if c else ()
                self.trucks[b][k] = (() if home[k] else self.trucks[b][k]) + stop
