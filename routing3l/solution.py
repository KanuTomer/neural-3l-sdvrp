"""Scoring and checking a finished solution (a list of routes). Every method (GA or neural)
is judged by this one function, with the one packer.

A route is a list of stops. A stop is either
  7                       customer 7 gets its whole order, or
  (7, ("c7_b0", "c7_b3"))  customer 7 gets only these boxes from this truck (split delivery).
Saved as JSON, the second kind becomes a list of lists, which the checker also accepts.
"""

from __future__ import annotations

from collections import Counter
from math import hypot
from typing import Any

from routing3l.instances import Instance
from routing3l.packer import check_packing, pack_best_of_4

Stop = int | tuple[int, tuple[str, ...]]


def customer_of(stop: Stop) -> int:
    return stop if isinstance(stop, int) else stop[0]


def route_distance(inst: Instance, route: list[Stop]) -> float:
    """Depot -> customers in order -> depot, straight-line (Euclidean) distance."""
    if not route:
        return 0.0
    points = [inst.depot_xy] + [inst.xy[customer_of(s)] for s in route] + [inst.depot_xy]
    return sum(hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(points, points[1:]))


def route_boxes(inst: Instance, route: list[Stop]) -> list[dict[str, Any]]:
    boxes = []
    for stop in route:
        if isinstance(stop, int):
            boxes += inst.boxes[stop]
        else:
            own = {b["box_id"]: b for b in inst.boxes[stop[0]]}
            boxes += [own[i] for i in stop[1]]
    return boxes


def _stop(inst: Instance, stop: Stop) -> tuple[int, list[str]]:
    """(customer, box ids) of a stop. Raises ValueError if the boxes are not that customer's."""
    cid, ids = (stop, None) if isinstance(stop, int) else stop
    if cid not in inst.boxes:
        raise ValueError(f"Bad solution: unknown customer {cid}")
    own = [b["box_id"] for b in inst.boxes[cid]]
    ids = own if ids is None else list(ids)
    if not ids or not set(ids) <= set(own):
        raise ValueError(f"Bad solution: stop at customer {cid} has no boxes, or boxes of someone else")
    return cid, ids


def evaluate_solution(inst: Instance, routes: list[list[Stop]], allow_split: bool = False) -> dict[str, Any]:
    """Return distance, truck count and per-route fill. Raises ValueError if any box is missing or
    delivered twice, a truck visits a customer twice, a customer is served by several trucks without
    allow_split, or a packing is geometrically invalid. Infeasible routes are counted and reported,
    never hidden."""
    stops = [[_stop(inst, s) for s in route] for route in routes]
    visits = Counter(cid for route in stops for cid, _ in route)
    missing = set(inst.customer_ids) - set(visits)
    repeated = {c for c, n in visits.items() if n > 1}
    if missing or (repeated and not allow_split):
        raise ValueError(f"Bad solution: missing {sorted(missing)}, repeated {sorted(repeated)}")
    if any(len({cid for cid, _ in route}) < len(route) for route in stops):
        raise ValueError("Bad solution: a truck visits the same customer twice")
    delivered = Counter(b for route in stops for _, ids in route for b in ids)
    wrong = [b["box_id"] for c in inst.customer_ids for b in inst.boxes[c] if delivered[b["box_id"]] != 1]
    if wrong:
        raise ValueError(f"Bad solution: boxes not delivered exactly once: {wrong[:5]}")

    truck_volume = inst.container["L"] * inst.container["W"] * inst.container["H"]
    details = []
    for route, parts in zip(routes, stops):
        packing = pack_best_of_4(inst.container, route_boxes(inst, parts))
        check_packing(inst.container, packing)
        details.append({
            "route": route,
            "distance": route_distance(inst, parts),
            "feasible": packing["feasible"],
            "fill": packing["packed_volume"] / truck_volume,
            "placements": packing["placements"],  # where the packer put each box
        })
    return {
        "total_distance": sum(d["distance"] for d in details),
        "trucks": len(routes),
        "infeasible_routes": sum(not d["feasible"] for d in details),
        "mean_fill": sum(d["fill"] for d in details) / len(details) if details else 0.0,
        "split_customers": len(repeated),
        "extra_stops": sum(visits.values()) - len(visits),
        "routes": details,
    }
