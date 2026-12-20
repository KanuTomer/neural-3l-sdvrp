"""Classical routing methods, as reference points for the GA and the neural network.

None of them learn or use randomness. Every route they build is confirmed by the one packer.

  nearest   Drive to the nearest unserved customer. If its boxes don't fit, the truck goes
            home and a new truck starts from the depot.
  savings   Clarke & Wright (1964). Start with one truck per customer. Joining the end of one
            trip to the start of another saves d(depot,a) + d(depot,b) - d(a,b). Go through the
            pairs from the largest saving down and join the trips whenever the boxes still fit.
  two_opt   Improve finished routes: reverse any section of a route that makes it shorter, and
            repeat until nothing helps. Customers never change truck.

With split delivery (stage 3, routing3l/split.py) there are two more steps after 2-opt:
  move      Move a whole order to another truck whenever that shortens the routes.
  split     The same, but the order may also be divided over 2 or 3 trucks.
Comparing the two shows what splitting itself adds.
"""
from __future__ import annotations

import time
from math import hypot
from typing import Any, Callable

from routing3l import packer
from routing3l.compiled_packer import fits_best_of_4
from routing3l.instances import Instance
from routing3l.solution import Stop, evaluate_solution, route_boxes, route_distance
from routing3l.split import MAX_PARTS, SplitDecoder, split_move

Route = list[Stop]


def _dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])


def fits(inst: Instance, route: Route) -> bool:
    return fits_best_of_4(inst.container, route_boxes(inst, route))


def nearest(inst: Instance) -> list[Route]:
    left, routes = set(inst.customer_ids), []
    while left:
        route, pos = [], inst.depot_xy
        while left:
            c = min(left, key=lambda cid: (_dist(inst.xy[cid], pos), cid))
            if route and not fits(inst, route + [c]):  # one customer always fits (instances.py)
                break
            route.append(c)
            left.remove(c)
            pos = inst.xy[c]
        routes.append(route)
    return routes


def savings(inst: Instance) -> list[Route]:
    ids, xy, depot = inst.customer_ids, inst.xy, inst.depot_xy
    pairs = sorted(((_dist(depot, xy[a]) + _dist(depot, xy[b]) - _dist(xy[a], xy[b]), a, b)
                    for i, a in enumerate(ids) for b in ids[i + 1:]), reverse=True)
    trip = {c: [c] for c in ids}  # customer -> the trip it is on now
    for saving, a, b in pairs:
        if saving <= 0:
            break
        first, second = trip[a], trip[b]
        # Only the two ends of a trip touch the depot, so only they can be joined.
        if first is second or a not in (first[0], first[-1]) or b not in (second[0], second[-1]):
            continue
        joined = (first if first[-1] == a else first[::-1]) + (second if second[0] == b else second[::-1])
        if fits(inst, joined):
            for c in joined:
                trip[c] = joined
    return list({id(r): r for r in trip.values()}.values())


def two_opt(inst: Instance, routes: list[Route]) -> list[Route]:
    """The packer also tries the boxes in route order, so each reversed route is checked again."""
    result = []
    for route in routes:
        best, improved = route_distance(inst, route), True
        while improved:
            improved = False
            for i in range(len(route) - 1):
                for j in range(i + 1, len(route)):
                    candidate = route[:i] + route[i:j + 1][::-1] + route[j + 1:]
                    d = route_distance(inst, candidate)
                    if d < best - 1e-9 and fits(inst, candidate):
                        route, best, improved = candidate, d, True
        result.append(route)
    return result


METHODS: dict[str, Callable[[Instance], list[Route]]] = {
    "nearest": nearest,
    "nearest+2opt": lambda inst: two_opt(inst, nearest(inst)),
    "savings": savings,
    "savings+2opt": lambda inst: two_opt(inst, savings(inst)),
}


def _with_moves(start: str, max_parts: int) -> Callable[[Instance], list[Route]]:
    return lambda inst: two_opt(inst, split_move(SplitDecoder(inst), METHODS[start](inst), max_parts))


MOVE_METHODS = {f"{start}+{name}": _with_moves(start, parts)
                for start in ("nearest+2opt", "savings+2opt") for name, parts in (("move", 1), ("split", MAX_PARTS))}


def run_heuristic(instance_data: dict[str, Any], method: str) -> dict[str, Any]:
    """Run one method; the result is checked by evaluate_solution and has the same fields as run_ga."""
    inst = Instance(instance_data)
    calls, seconds = packer.STATS.calls, packer.STATS.seconds
    start = time.perf_counter()
    routes = (METHODS | MOVE_METHODS)[method](inst)
    runtime = time.perf_counter() - start
    calls, seconds = packer.STATS.calls - calls, packer.STATS.seconds - seconds
    checked = evaluate_solution(inst, routes, allow_split=method.endswith("+split"))
    return {
        "method": method,
        "instance": instance_data.get("name"),
        "total_distance": checked["total_distance"],
        "trucks": checked["trucks"],
        "infeasible_routes": checked["infeasible_routes"],
        "mean_fill": checked["mean_fill"],
        "routes": routes,
        "runtime_seconds": runtime,
        "packer_calls": calls,
        "packer_seconds": seconds,
    }
