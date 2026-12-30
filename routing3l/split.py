"""Splitting a customer's order between trucks, without a network (stage 3).

Routes here are lists of stops (solution.py): 7 is customer 7's whole order, (7, box ids) part of it.

  SplitDecoder.part    Which boxes of an order can still go on a truck: try them from the largest down
                       and keep each one the packer can load with everything already there. Once a box is
                       refused, its identical copies are not tried (stage 5d: orders with many copies).
  SplitDecoder.decode  Cut an ordering of customers into trucks twice, and keep the shorter result:
                       once without splitting, like PackingDecoder, and once where a truck that has no
                       room for the next order takes part of it, if that is worth the extra drive. The
                       next truck then starts with the rest.
  split_move           Improve finished routes: take one customer off its truck(s) and divide its
                       boxes over other trucks, whenever the trucks together then drive less.

Every truck is confirmed by the one packer.
"""
from __future__ import annotations

import time
from itertools import combinations
from typing import Iterable

from routing3l.ga_baseline_c import PackingDecoder
from routing3l.instances import Instance
from routing3l.solution import Stop, customer_of, loads, route_distance

Route = list[Stop]
MAX_PARTS = 3  # split_move divides one order over at most this many trucks
USUAL_FILL = 0.6  # about how full trucks get with splitting (measured on development problems)


class WholeDecoder(PackingDecoder):
    """PackingDecoder with the compiled packer: the same routes, sooner. Use it when comparing run
    times with SplitDecoder, so that both use the same check."""

    def _loads(self, route: Route) -> bool:
        return loads(self.inst, route)


class SplitDecoder(WholeDecoder):
    def __init__(self, inst: Instance, cache_limit: int = 500_000) -> None:
        super().__init__(inst, cache_limit)
        self.ids = {c: tuple(b["box_id"] for b in inst.boxes[c]) for c in inst.customer_ids}
        self.volume = {b["box_id"]: b["length"] * b["width"] * b["height"]
                       for c in inst.customer_ids for b in inst.boxes[c]}
        self.kind = {b["box_id"]: (b["length"], b["width"], b["height"], b.get("weight"), bool(b.get("fragile")))
                     for c in inst.customer_ids for b in inst.boxes[c]}  # boxes of one kind are identical
        self.truck = inst.container["L"] * inst.container["W"] * inst.container["H"]
        self.parts: dict[tuple, tuple[str, ...]] = {}
        self.trucks_first = False  # decode: prefer the cut with fewer trucks, then the shorter one (stage 7)

    # --- boxes --------------------------------------------------------------------------------

    def boxes(self, stop: Stop) -> tuple[str, ...]:
        return self.ids[stop] if isinstance(stop, int) else stop[1]

    def stop(self, cid: int, boxes: Iterable[str]) -> Stop:
        """Boxes in their original order; a whole order is written as just the customer number."""
        boxes = set(boxes)
        return cid if len(boxes) == len(self.ids[cid]) else (cid, tuple(b for b in self.ids[cid] if b in boxes))

    def size(self, boxes: Iterable[str]) -> float:
        return sum(self.volume[b] for b in boxes)

    def free(self, route: Route) -> float:
        return self.truck - sum(self.size(self.boxes(s)) for s in route)

    def part(self, route: Route, stop: Stop, at: int | None = None) -> tuple[str, ...]:
        """The boxes of `stop` that can join `route` at position `at` (default: last). May be empty."""
        at = len(route) if at is None else at
        key = (tuple(route), stop, at)
        if key not in self.parts:
            cid, room, taken, refused = customer_of(stop), self.free(route), [], set()
            for box in sorted(self.boxes(stop), key=self.volume.__getitem__, reverse=True):
                if self.kind[box] in refused:
                    continue
                if self.volume[box] <= room and self.fits(route[:at] + [self.stop(cid, taken + [box])] + route[at:]):
                    taken.append(box)
                    room -= self.volume[box]
                else:
                    refused.add(self.kind[box])
            if len(self.parts) >= self.cache_limit:
                self.parts.clear()
            self.parts[key] = tuple(taken)
        return self.parts[key]

    # --- cutting an ordering into trucks --------------------------------------------------------

    def distance(self, routes: list[Route]) -> float:
        return sum(route_distance(self.inst, r) for r in routes)

    def decode(self, order: list[int]) -> list[Route]:
        return min(self.decode_whole(order), self.decode_split(order),
                   key=lambda routes: (len(routes) if self.trucks_first else 0, self.distance(routes)))

    def decode_whole(self, order: list[int]) -> list[Route]:
        return super().decode(order)

    def decode_split(self, order: list[int]) -> list[Route]:
        routes: list[Route] = []
        route: Route = []
        for cid in order:
            stop: Stop = cid
            if route and not self.fits(route + [cid]):
                part = self.part(route, cid)
                rest = self.stop(cid, set(self.ids[cid]) - set(part))
                # The rest must fit an empty truck; a whole order always does (instances.py).
                if part and self._worthwhile(route, cid, part) and self.fits([rest]):
                    route, stop = route + [self.stop(cid, part)], rest
                routes.append(route)
                route = []
            route = route + [stop]
        return routes + [route] if route else routes

    def _worthwhile(self, route: Route, cid: int, part: tuple[str, ...]) -> bool:
        """Is the extra drive shorter than this part's share of a separate trip to the customer?"""
        extra = route_distance(self.inst, route + [cid]) - route_distance(self.inst, route)
        return extra < route_distance(self.inst, [cid]) * self.size(part) / (USUAL_FILL * self.truck)


def split_move(decoder: SplitDecoder, routes: list[Route], max_parts: int = MAX_PARTS,
               deadline: float | None = None) -> list[Route]:
    """Repeat until nothing helps: take a customer off its truck(s) and give its boxes to the truck, or
    the 2-3 trucks, that add the least distance. max_parts=1 only moves whole orders. After `deadline`
    (a time.perf_counter() value) it stops and returns the best routes so far, which are always complete."""
    inst = decoder.inst
    improved = True
    while improved:
        improved = False
        for cid in inst.customer_ids:
            others = [r for r in ([s for s in r if customer_of(s) != cid] for r in routes) if r]
            base = decoder.distance(others)
            saved = decoder.distance(routes) - base
            spots = []
            for i, r in enumerate(others):
                d = route_distance(inst, r)
                spots.append(min((route_distance(inst, r[:at] + [cid] + r[at:]) - d, i, at) for at in range(len(r) + 1)))
            groups = [(sum(x[0] for x in g), n, g) for n in range(1, max_parts + 1) for g in combinations(spots, n)]
            for cost, _, group in sorted(g for g in groups if g[0] < saved - 1e-6):
                if deadline is not None and time.perf_counter() > deadline:
                    return routes
                new = _share(decoder, others, cid, group)
                # Also check trucks that only lost boxes: for a heuristic packer, fewer boxes can fit worse.
                # The estimate counts every truck in the group, but the order may fit in fewer. With a distance
                # table that breaks the triangle inequality an insertion can cost less than nothing, so the
                # estimate can promise a gain that isn't there; check the real distance (stage 5c).
                if (new and decoder.distance(new) < decoder.distance(routes) - 1e-9
                        and all(map(decoder.fits, new))):
                    routes, improved = new, True
                    break
    return routes


def _share(decoder: SplitDecoder, routes: list[Route], cid: int, group: tuple) -> list[Route] | None:
    """Give the customer's boxes to these trucks, the emptiest first; None if they cannot take them all."""
    left = decoder.ids[cid]
    if sum(decoder.free(routes[i]) for _, i, _ in group) < decoder.size(left):
        return None
    routes = routes[:]
    group = sorted(group, key=lambda x: -decoder.free(routes[x[1]]))
    for n, (_, i, at) in enumerate(group, 1):
        stop = decoder.stop(cid, left)
        r = routes[i]
        if n == len(group):
            part = left if decoder.fits(r[:at] + [stop] + r[at:]) else ()
        else:
            part = decoder.part(r, stop, at)
        if not part:
            return None
        routes[i] = r[:at] + [decoder.stop(cid, part)] + r[at:]
        left = tuple(b for b in left if b not in part)
        if not left:
            return routes
    return None
