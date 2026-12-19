"""Builds many routes at once, one customer at a time, for training the neural route builder.

B instances are solved side by side, each K times ("rollouts"). All state is held in tensors
of shape [B, K, ...], so one step moves B*K trucks together on the GPU.

One step, for each rollout:
  * action 0: the truck goes home; the next customer starts a new truck.
  * action c: serve customer c. If c's boxes don't fit in the truck, it goes home first and c
    starts a new truck. This is the rule of baseline C's decoder, so with the packer as the
    loading check, an order gives exactly the same trucks here as there.
Whole deliveries only: a customer can be chosen once, with all its boxes.

Whether the boxes fit is answered by a swappable loading check:
  MLPCheck     tiny network on running totals; fastest
  FitNetCheck  attention network on the truck's boxes; more accurate, slower
  PackerCheck  the real packer, on the CPU; used for every result that is reported
The two networks are guesses: a truck they accept may be one the packer rejects. They are for
training only.
"""
from __future__ import annotations

from concurrent.futures import Executor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import torch

from routing3l.fit_mlp import running_features
from routing3l.fit_model import FitNet
from routing3l.instances import BOXES_PER_CUSTOMER, Instance
from routing3l.packer import pack_best_of_4
from routing3l.predict_decoder import VOL_CAP, MLPPredictor
from routing3l.solution import route_boxes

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
        boxes = np.zeros((self.B, self.N + 1, BOXES_PER_CUSTOMER[1], 3), dtype=np.int16)
        for b, inst in enumerate(self.instances):
            if inst.customer_ids != list(range(1, self.N + 1)):
                raise ValueError("every instance in a batch needs customers numbered 1..N, with the same N")
            xy[b] = [inst.depot_xy] + [inst.xy[c] for c in inst.customer_ids]
            for c in inst.customer_ids:
                for j, box in enumerate(inst.boxes[c]):  # mm, rounded as in the fit predictors' training data
                    boxes[b, c, j] = [round(box[k]) for k in ("length", "width", "height")]
        totals = running_features(boxes)[:, :, -1]  # each customer's own totals, [B, N+1, 14]
        self.xy = torch.as_tensor(xy, device=self.device)
        self.boxes = torch.as_tensor(boxes, device=self.device)
        self.nbox = (self.boxes[..., 0] > 0).sum(-1)
        self.totals = torch.as_tensor(totals, device=self.device)
        self.volume = self.totals[..., 0]  # fraction of the truck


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
        a, b = self.batch.xy[self._b, start].double(), self.batch.xy[self._b, end].double()
        return (a - b).norm(dim=-1)

    def step(self, action: torch.Tensor) -> None:
        """action [B, K]: a customer (1..N), or 0 to go home. Must be allowed()."""
        depot = torch.zeros_like(action)
        going = action > 0
        loaded = self.load_count > 0
        ask = going & loaded  # one customer always fits an empty truck
        fits = self.check.fits(action, ask)
        goes_home = loaded & ~(going & fits)
        starts = going & (goes_home | ~loaded)

        self.distance += torch.where(goes_home, self._leg(self.position, depot), 0.0)
        leg = self._leg(torch.where(starts, depot, self.position), action)
        self.distance += torch.where(going, leg, 0.0)

        self.check.load(action, goes_home)
        keep = ~goes_home
        self.load_count = self.load_count * keep + going
        self.totals = add_totals(self.totals * keep[..., None], self.batch.totals[self._b, action])
        self.trucks += starts
        self.position = action
        self.served[self._b, self._k, action] = True
        self._log.append((action, self.trucks.clone()))

        # The last truck drives home as soon as everyone is served.
        last = going & self.finished
        self.distance += torch.where(last, self._leg(action, depot), 0.0)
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


def _packs(container: dict[str, float], boxes: list[dict[str, Any]]) -> bool:
    return pack_best_of_4(container, boxes)["feasible"]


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
        boxes = [route_boxes(inst, list(route)) for inst, (_, route) in zip(insts, new)]
        run = partial(self.pool.map, chunksize=16) if self.pool else map
        for (b, route), answer in zip(new, run(_packs, [i.container for i in insts], boxes)):
            self.cache[b][route] = answer
        out = torch.zeros(ask.shape, dtype=torch.bool)
        for b, k, route in asked:
            out[b, k] = self.cache[b][route]
        return out.to(ask.device)

    def load(self, customer: torch.Tensor, goes_home: torch.Tensor) -> None:
        for b, (row, home) in enumerate(zip(customer.tolist(), goes_home.tolist())):
            for k, c in enumerate(row):
                self.trucks[b][k] = (() if home[k] else self.trucks[b][k]) + ((c,) if c else ())
