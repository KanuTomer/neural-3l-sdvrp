"""The packer as compiled code, so that training can use real loading answers instead of guesses.

It runs compiled_packer.py for all rollouts at once on the CPU's cores. tests/test_compiled_check.py
compares its answers with the original packer. Final solutions are still checked by packer.py.

  CompiledCheck       like PackerCheck, for RouteSimulator
  SplitCompiledCheck  like SplitPackerCheck, for SplitSimulator
"""
from __future__ import annotations

import numpy as np
import torch
from numba import njit, prange

from routing3l.compiled_packer import _fits, _route_placed, _route_points, _same_loading
from routing3l.packer import EPSILON
from routing3l.simulator import InstanceBatch, LoadCheck


@njit(cache=True)
def _copy_of_refused(dims, r, refused, n):
    """Is box r (a row of dims) as large, side by side, as one of the n refused boxes?"""
    for i in range(n):
        o = refused[i]
        if dims[o, 0] == dims[r, 0] and dims[o, 1] == dims[r, 1] and dims[o, 2] == dims[r, 2]:
            return True
    return False


@njit(cache=True)
def _same_refused(dims, fragile, weight, r, refused, n):
    """_copy_of_refused under the loading rules: identical means the same weight and fragility too."""
    for i in range(n):
        o = refused[i]
        if (dims[o, 0] == dims[r, 0] and dims[o, 1] == dims[r, 1] and dims[o, 2] == dims[r, 2]
                and fragile[o] == fragile[r] and weight[o] == weight[r]):
            return True
    return False


@njit(cache=True, parallel=True)
def _parts(dims, slot, loads, counts, customer, waiting, ask, truck, splitting):
    """For every rollout that asks: which of the customer's waiting boxes join the truck's load?"""
    B, K, S = waiting.shape
    out = np.zeros_like(waiting)
    for q in prange(B * K):
        b, k = q // K, q % K
        if not ask[b, k]:
            continue
        c, n = customer[b, k], counts[b, k]
        size = n + S
        boxes, order, key = np.empty(size, np.int64), np.empty(size, np.int64), np.empty(size, np.float64)
        spaces = np.empty((3 * size + 1, 3), np.float64)
        boxes[:n] = loads[b, k, :n]
        on = np.zeros(S, np.bool_)  # by box number; the packer sees a customer's boxes in that order

        def fits_with(m):  # the m boxes already in `boxes`, then the chosen ones
            for i in range(S):
                if on[i]:
                    boxes[m] = c * S + i
                    m += 1
            return _fits(dims[b], boxes, m, truck, order, key, spaces)

        for j in range(S):
            on[slot[b, c, j]] = waiting[b, k, j]
        if fits_with(n):
            out[b, k] = waiting[b, k]
            continue
        if not splitting:
            continue
        on[:] = False
        refused, no = np.empty(S, np.int64), 0  # once a box is refused, its copies are not tried (split.py)
        for j in range(S):
            r = c * S + slot[b, c, j]
            if waiting[b, k, j] and not _copy_of_refused(dims[b], r, refused, no):
                on[slot[b, c, j]] = True
                if fits_with(n):
                    out[b, k, j] = True
                else:
                    on[slot[b, c, j]] = False
                    refused[no] = r
                    no += 1
        # The rest must fit an empty truck by itself, or the truck takes nothing (as in SplitDecoder).
        for j in range(S):
            on[slot[b, c, j]] = waiting[b, k, j] and not out[b, k, j]
        if not fits_with(0):
            out[b, k] = False
    return out


@njit(cache=True)
def _route_fits(dims, fragile, weight, boxes, stops, m, nstops, truck, upright, lifo, fragility, max_weight,
                points_packer, support, stop_of, order, key, spaces, points, placed):
    """compiled_packer.fits_route for the m boxes in `boxes` (row numbers), box i at stop stops[i]."""
    total = 0.0
    for i in range(m):
        total += weight[boxes[i]]
        stop_of[boxes[i]] = stops[i]
    if total > max_weight + EPSILON:
        return False
    tried = np.empty((4, m), np.int64)
    for kind in range(4):  # packer._orderings, inside each stop: as given, by volume, by footprint, by height
        n = 0
        for st in range(nstops - 1, -1, -1):  # the last stop is loaded first
            first = n
            for i in range(m):
                if stops[i] != st:
                    continue
                r = boxes[i]
                k = (0.0 if kind == 0 else dims[r, 0] * dims[r, 1] * dims[r, 2] if kind == 1
                     else dims[r, 0] * dims[r, 1] if kind == 2 else dims[r, 2])
                j = n
                while j > first and key[j - 1] < k:  # largest first; ties keep their order
                    key[j], order[j] = key[j - 1], order[j - 1]
                    j -= 1
                key[j], order[j] = k, r
                n += 1
        tried[kind] = order[:n]
        again = False
        for other in range(kind):
            again = again or _same_loading(dims, stop_of, fragile, tried[kind], tried[other])
        if again:
            continue
        if points_packer:
            if _route_points(dims, stop_of, fragile, order[:n], truck, upright, lifo, fragility, support, points, placed):
                return True
        elif _route_placed(dims, stop_of, fragile, order[:n], truck, upright, lifo, fragility, spaces, placed):
            return True
    return False


@njit(cache=True, parallel=True)
def _parts_rules(dims, fragile, weight, slot, loads, stops, counts, nstops, customer, waiting, ask, truck, splitting,
                 upright, lifo, fragility, max_weight, points_packer, support):
    """_parts under the loading rules: the customer's boxes join the truck as its next stop."""
    B, K, S = waiting.shape
    out = np.zeros_like(waiting)
    for q in prange(B * K):
        b, k = q // K, q % K
        if not ask[b, k]:
            continue
        c, n, t = customer[b, k], counts[b, k], nstops[b, k]
        size = n + S
        boxes, at = np.empty(size, np.int64), np.empty(size, np.int64)
        order, key = np.empty(size, np.int64), np.empty(size, np.float64)
        stop_of = np.zeros(dims.shape[1], np.float64)
        spaces, points, placed = np.empty((3 * size + 1, 8)), np.empty((9 * size + 1, 5)), np.empty((size, 8))
        boxes[:n], at[:n] = loads[b, k, :n], stops[b, k, :n]
        on = np.zeros(S, np.bool_)  # by box number; the packer sees a customer's boxes in that order

        for j in range(S):
            on[slot[b, c, j]] = waiting[b, k, j]
        m = n
        for i in range(S):
            if on[i]:
                boxes[m], at[m] = c * S + i, t
                m += 1
        if _route_fits(dims[b], fragile[b], weight[b], boxes, at, m, t + 1, truck, upright, lifo, fragility,
                       max_weight, points_packer, support, stop_of, order, key, spaces, points, placed):
            out[b, k] = waiting[b, k]
            continue
        if not splitting:
            continue
        on[:] = False
        refused, no = np.empty(S, np.int64), 0  # once a box is refused, its copies are not tried (split.py)
        for j in range(S):
            r = c * S + slot[b, c, j]
            if waiting[b, k, j] and not _same_refused(dims[b], fragile[b], weight[b], r, refused, no):
                on[slot[b, c, j]] = True
                m = n
                for i in range(S):
                    if on[i]:
                        boxes[m], at[m] = c * S + i, t
                        m += 1
                if _route_fits(dims[b], fragile[b], weight[b], boxes, at, m, t + 1, truck, upright, lifo, fragility,
                               max_weight, points_packer, support, stop_of, order, key, spaces, points, placed):
                    out[b, k, j] = True
                else:
                    on[slot[b, c, j]] = False
                    refused[no] = r
                    no += 1
        # The rest must fit an empty truck by itself, or the truck takes nothing (as in SplitDecoder).
        m = 0
        for j in range(S):
            if waiting[b, k, j] and not out[b, k, j]:
                boxes[m], at[m] = c * S + slot[b, c, j], 0
                m += 1
        if m:  # in box-number order, as the packer sees them
            for i in range(1, m):
                v, j = boxes[i], i
                while j > 0 and boxes[j - 1] > v:
                    boxes[j] = boxes[j - 1]
                    j -= 1
                boxes[j] = v
            if not _route_fits(dims[b], fragile[b], weight[b], boxes, at, m, 1, truck, upright, lifo, fragility,
                               max_weight, points_packer, support, stop_of, order, key, spaces, points, placed):
                out[b, k] = False
    return out


@njit(cache=True, parallel=True)
def _load_rules(slot, loads, stops, counts, nstops, customer, taken, goes_home):
    """_load, also keeping each box's stop number in the truck."""
    B, K, S = taken.shape
    for b in prange(B):
        for k in range(K):
            if goes_home[b, k]:
                counts[b, k], nstops[b, k] = 0, 0
            n, c, t = counts[b, k], customer[b, k], nstops[b, k]
            on = np.zeros(S, np.bool_)
            for j in range(S):
                on[slot[b, c, j]] = taken[b, k, j]
            for i in range(S):
                if on[i]:
                    loads[b, k, n], stops[b, k, n] = c * S + i, t
                    n += 1
            if n > counts[b, k]:
                nstops[b, k] = t + 1
            counts[b, k] = n


@njit(cache=True, parallel=True)
def _load(slot, loads, counts, customer, taken, goes_home):
    B, K, S = taken.shape
    for b in prange(B):
        for k in range(K):
            n, c = 0 if goes_home[b, k] else counts[b, k], customer[b, k]
            on = np.zeros(S, np.bool_)
            for j in range(S):
                on[slot[b, c, j]] = taken[b, k, j]
            for i in range(S):
                if on[i]:
                    loads[b, k, n] = c * S + i
                    n += 1
            counts[b, k] = n


class SplitCompiledCheck:
    splitting = True

    def start(self, batch: InstanceBatch, rollouts: int) -> None:
        B, N, S, _ = batch.boxes.shape
        self.dims = np.zeros((B, N * S, 3))
        for b, inst in enumerate(batch.instances):
            for c in inst.customer_ids:
                for i, box in enumerate(inst.boxes[c]):
                    self.dims[b, c * S + i] = box["length"], box["width"], box["height"]
        self.slot = batch.slot
        first = batch.instances[0]
        self.truck = np.array([first.container[k] for k in "LWH"])
        self.loads = np.zeros((B, rollouts, int(batch.nbox.sum(1).max()) + S), np.int64)  # never too short
        self.counts = np.zeros((B, rollouts), np.int64)
        # Stage 5: with loading rules, every box also keeps its stop number in the truck.
        self.rules = first.rules
        if any(inst.rules != self.rules or inst.container != first.container for inst in batch.instances):
            raise ValueError("every instance in a batch needs the same truck and loading rules")
        if self.rules is not None:
            self.fragile, self.weight = np.zeros((B, N * S), np.bool_), np.zeros((B, N * S))
            for b, inst in enumerate(batch.instances):
                for c in inst.customer_ids:
                    for i, box in enumerate(inst.boxes[c]):
                        self.fragile[b, c * S + i] = bool(box.get("fragile", False))
                        self.weight[b, c * S + i] = float(box.get("weight", 0.0))
            limit = first.container.get("max_weight") if self.rules.weight else None
            self.max_weight = np.inf if limit is None else float(limit)
            self.stops = np.zeros_like(self.loads)
            self.nstops = np.zeros_like(self.counts)

    def part(self, customer: torch.Tensor, waiting: torch.Tensor, ask: torch.Tensor) -> torch.Tensor:
        if self.rules is None:
            out = _parts(self.dims, self.slot, self.loads, self.counts, customer.cpu().numpy(), waiting.cpu().numpy(),
                         ask.cpu().numpy(), self.truck, self.splitting)
        else:
            r = self.rules
            out = _parts_rules(self.dims, self.fragile, self.weight, self.slot, self.loads, self.stops, self.counts,
                               self.nstops, customer.cpu().numpy(), waiting.cpu().numpy(), ask.cpu().numpy(), self.truck,
                               self.splitting, r.upright, r.lifo, r.fragility, self.max_weight, r.packer == "points",
                               r.support)
        return torch.as_tensor(out, device=ask.device)

    def load(self, customer: torch.Tensor, taken: torch.Tensor, goes_home: torch.Tensor) -> None:
        if self.rules is None:
            _load(self.slot, self.loads, self.counts, customer.cpu().numpy(), taken.cpu().numpy(), goes_home.cpu().numpy())
        else:
            _load_rules(self.slot, self.loads, self.stops, self.counts, self.nstops, customer.cpu().numpy(),
                        taken.cpu().numpy(), goes_home.cpu().numpy())


class CompiledCheck(LoadCheck):
    def start(self, batch: InstanceBatch, rollouts: int) -> None:
        batch.add_split_data()
        self.batch, self.inner = batch, SplitCompiledCheck()
        self.inner.splitting = False
        self.inner.start(batch, rollouts)
        self._b = torch.arange(batch.B, device=batch.device)[:, None]

    def fits(self, customer: torch.Tensor, ask: torch.Tensor) -> torch.Tensor:
        return self.inner.part(customer, self.batch.has_box[self._b, customer], ask).any(-1)

    def load(self, customer: torch.Tensor, goes_home: torch.Tensor) -> None:
        self.inner.load(customer, self.batch.has_box[self._b, customer], goes_home)
