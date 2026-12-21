"""Scoring and checking a finished solution (a list of routes). Every method (GA or neural)
is judged by this one function, with the one packer.

A route is a list of stops. A stop is either
  7                       customer 7 gets its whole order, or
  (7, ("c7_b0", "c7_b3"))  customer 7 gets only these boxes from this truck (split delivery).
Saved as JSON, the second kind becomes a list of lists, which the checker also accepts.
"""

from __future__ import annotations

from collections import Counter
from typing import Any

from routing3l.instances import Instance
from routing3l.compiled_packer import fits_route
from routing3l.packer import check_packing, pack_route

Stop = int | tuple[int, tuple[str, ...]]


def customer_of(stop: Stop) -> int:
    return stop if isinstance(stop, int) else stop[0]


def route_distance(inst: Instance, route: list[Stop]) -> float:
    """Depot -> customers in order -> depot: straight lines, or the problem's distance table (stage 5c)."""
    if not route:
        return 0.0
    sites = [0] + [customer_of(s) for s in route] + [0]
    return sum(inst.distance(a, b) for a, b in zip(sites, sites[1:]))


def route_stops(inst: Instance, route: list[Stop]) -> list[list[dict[str, Any]]]:
    """The boxes of each stop, in visiting order."""
    stops = []
    for stop in route:
        if isinstance(stop, int):
            stops.append(list(inst.boxes[stop]))
        else:
            own = {b["box_id"]: b for b in inst.boxes[stop[0]]}
            stops.append([own[i] for i in stop[1]])
    return stops


def route_boxes(inst: Instance, route: list[Stop]) -> list[dict[str, Any]]:
    return [b for stop in route_stops(inst, route) for b in stop]


def direct_trips(inst: Instance) -> tuple[list[list[Stop]], dict[str, Any]]:
    """Forced splits (stage 5): orders the packer cannot load into an empty truck by themselves.

    Such an order first sends out full trucks straight to the customer, until the rest fits one truck. Each
    trip takes the customer's boxes from the largest down, every box that still fits. This is how Bortfeldt
    and Yi treat big orders ("direct trips", their H variants). Returns the trips and the problem that is
    left, in which these customers keep only their remaining boxes. Without rules, or when every order
    fits, there are no trips and the problem is returned as it is.
    """
    if inst.rules is None:
        return [], inst.data
    trips: list[list[Stop]] = []
    rest: dict[int, list[str]] = {}
    for c in inst.customer_ids:
        left = list(inst.boxes[c])
        while not fits_route(inst.container, [left], inst.rules):
            load: list[dict[str, Any]] = []
            for b in sorted(left, key=lambda b: b["length"] * b["width"] * b["height"], reverse=True):
                if fits_route(inst.container, [load + [b]], inst.rules):
                    load.append(b)
            if not load:
                raise ValueError(f"A box of customer {c} fits no empty truck under the loading rules")
            ids = {b["box_id"] for b in load}
            # Keep the boxes in the order just checked: the packer's answer can depend on it.
            trips.append([(c, tuple(b["box_id"] for b in load))])
            left = [b for b in left if b["box_id"] not in ids]
        if len(left) < len(inst.boxes[c]):
            rest[c] = [b["box_id"] for b in left]
    if not trips:
        return [], inst.data
    gone = {b for trip in trips for _, ids in trip for b in ids}
    data = {**inst.data,
            "customers": [{**cu, "assigned_boxes": rest.get(cu["customer_id"], cu["assigned_boxes"])}
                          for cu in inst.data["customers"]],
            "boxes": [b for b in inst.data["boxes"] if b["box_id"] not in gone]}
    return trips, data


def with_trips(trips: list[list[Stop]], left: Instance, routes: list[list[Stop]]) -> list[list[Stop]]:
    """The direct trips plus routes found for the problem left over, written for the original problem."""
    def full(stop: Stop) -> Stop:
        if isinstance(stop, int) and any(customer_of(s) == stop for trip in trips for s in trip):
            return stop, tuple(b["box_id"] for b in left.boxes[stop])
        return stop
    return trips + [[full(s) for s in route] for route in routes]


def loads(inst: Instance, route: list[Stop]) -> bool:
    """Can one truck carry this route, under the instance's rules? The compiled packer; every method searches
    with this. Without rules it is the stage 1-4 check, which ignores the visiting order."""
    return fits_route(inst.container, route_stops(inst, route), inst.rules)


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
        packing = pack_route(inst.container, route_stops(inst, parts), inst.rules)
        check_packing(inst.container, packing, inst.rules, route_boxes(inst, parts))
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
