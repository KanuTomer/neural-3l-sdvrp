"""Scoring and checking a finished solution (a list of routes). Every method (GA or neural)
is judged by this one function, with the one packer."""

from __future__ import annotations

from math import hypot
from typing import Any

from routing3l.instances import Instance
from routing3l.packer import check_packing, pack_best_of_4


def route_distance(inst: Instance, route: list[int]) -> float:
    """Depot -> customers in order -> depot, straight-line (Euclidean) distance."""
    if not route:
        return 0.0
    points = [inst.depot_xy] + [inst.xy[c] for c in route] + [inst.depot_xy]
    return sum(hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(points, points[1:]))


def route_boxes(inst: Instance, route: list[int]) -> list[dict[str, Any]]:
    return [box for cid in route for box in inst.boxes[cid]]


def evaluate_solution(inst: Instance, routes: list[list[int]]) -> dict[str, Any]:
    """Return distance, truck count and per-route fill. Raises ValueError if any customer is
    missing or repeated, or a packing is geometrically invalid. Infeasible routes are counted
    and reported, never hidden."""
    served = [cid for route in routes for cid in route]
    if sorted(served) != sorted(inst.customer_ids):
        missing = set(inst.customer_ids) - set(served)
        repeated = {c for c in served if served.count(c) > 1}
        raise ValueError(f"Bad solution: missing {sorted(missing)}, repeated {sorted(repeated)}")

    truck_volume = inst.container["L"] * inst.container["W"] * inst.container["H"]
    details = []
    for route in routes:
        packing = pack_best_of_4(inst.container, route_boxes(inst, route))
        check_packing(inst.container, packing)
        details.append({
            "route": route,
            "distance": route_distance(inst, route),
            "feasible": packing["feasible"],
            "fill": packing["packed_volume"] / truck_volume,
        })
    return {
        "total_distance": sum(d["distance"] for d in details),
        "trucks": len(routes),
        "infeasible_routes": sum(not d["feasible"] for d in details),
        "mean_fill": sum(d["fill"] for d in details) / len(details) if details else 0.0,
        "routes": details,
    }
