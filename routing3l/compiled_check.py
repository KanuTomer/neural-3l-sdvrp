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

from routing3l.compiled_packer import _fits
from routing3l.simulator import InstanceBatch, LoadCheck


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
        for j in range(S):
            if waiting[b, k, j]:
                on[slot[b, c, j]] = True
                if fits_with(n):
                    out[b, k, j] = True
                else:
                    on[slot[b, c, j]] = False
        # The rest must fit an empty truck by itself, or the truck takes nothing (as in SplitDecoder).
        for j in range(S):
            on[slot[b, c, j]] = waiting[b, k, j] and not out[b, k, j]
        if not fits_with(0):
            out[b, k] = False
    return out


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
        self.truck = np.array([batch.instances[0].container[k] for k in "LWH"])
        self.loads = np.zeros((B, rollouts, int(batch.nbox.sum(1).max()) + S), np.int64)  # never too short
        self.counts = np.zeros((B, rollouts), np.int64)

    def part(self, customer: torch.Tensor, waiting: torch.Tensor, ask: torch.Tensor) -> torch.Tensor:
        out = _parts(self.dims, self.slot, self.loads, self.counts, customer.cpu().numpy(), waiting.cpu().numpy(),
                     ask.cpu().numpy(), self.truck, self.splitting)
        return torch.as_tensor(out, device=ask.device)

    def load(self, customer: torch.Tensor, taken: torch.Tensor, goes_home: torch.Tensor) -> None:
        _load(self.slot, self.loads, self.counts, customer.cpu().numpy(), taken.cpu().numpy(), goes_home.cpu().numpy())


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
