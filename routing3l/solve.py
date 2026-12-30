"""One problem in, one checked solution out: what the demo app and the API both call (stage 4).

  sample_problem   A problem from the project's own generator, by kind and number, with the depot near the middle.
  check_problem    Check a problem someone else wrote, and return a clean copy. ValueError says what is wrong.
  solve            Solve a problem with one method. The answer holds the routes and where every box goes.
  warm_up          Run every method once, so that the first real answer isn't slow.

Every method is used the way it was tested in stage 3 (scripts/run_split_test.py), clean-up included:
with splitting, the version the final test calls "with splitting"; without, the one ending in "+move".
Only the GAs' number of generations can differ. Every truck is confirmed by the original packer.
"""
from __future__ import annotations

import random
import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from routing3l.compiled_check import CompiledCheck, SplitCompiledCheck
from routing3l.compiled_packer import fits_best_of_4
from routing3l.ga_baseline_c import GAConfig
from routing3l.ga_proposed import run_proposed
from routing3l.heuristics import savings, two_opt
from routing3l.instances import CONTAINER, GRID, Instance, generate_instance
from routing3l.route_model import RouteNet, build_routes
from routing3l.simulator import InstanceBatch, MLPCheck
from routing3l.solution import Stop, customer_of, direct_trips, evaluate_solution, with_trips
from routing3l.split import MAX_PARTS, SplitDecoder, WholeDecoder, split_move

RESULTS = Path(__file__).resolve().parent.parent / "results"
KINDS = {"R20": (20, "normal"), "L20": (20, "large"), "R50": (50, "normal")}  # customers, orders
SAMPLE_SEED, SAMPLES = 3_000_000, 100_000  # problems no training, development or test run has used
# Baseline C, the other GA in the reports, is left out of the demo at the author's request.
METHODS = {"network": "Neural network", "savings": "Savings", "proposed": "Proposed model (GA)"}
GAS = ("proposed",)
MAX_GENS = 1000
GA_SHARE = 0.5  # with a time limit, the GA may search for half of it; the rest is left for the clean-up

MAX_CUSTOMERS, MAX_BOXES, SMALLEST_BOX = 50, 30, 10.0  # limits for other people's problems (boxes per order; mm)
# Average order, as a share of the truck: 0.03-0.08 in normal problems and 0.20-0.30 in large ones.
NORMAL_ORDERS, LARGE_ORDERS, BETWEEN = (0.025, 0.08), (0.20, 0.30), 0.12

# The network's loading check runs on several threads and must not be called twice at the same time.
_network_lock = threading.Lock()


# --- problems -----------------------------------------------------------------------------------

MIDDLE = (300, 700)  # sample problems keep their depot in this part of the map, on both axes
_middle_seeds: list[int] = []
_seeds_lock = threading.Lock()


def _sample_seed(number: int) -> int:
    """The seed of sample problem `number`: the number-th seed from SAMPLE_SEED whose depot lands in the middle.

    The generator draws the depot first, so two random numbers tell where it goes. A depot at the edge of the map
    makes every route a long spoke from that edge, which is a fair problem but a poor picture.
    """
    with _seeds_lock:
        seed = _middle_seeds[-1] + 1 if _middle_seeds else SAMPLE_SEED
        while len(_middle_seeds) <= number:  # all 100,000 take about 4 s; warm_up finds them at start-up
            rng = random.Random(seed)
            if all(MIDDLE[0] <= rng.randint(0, GRID) <= MIDDLE[1] for _ in range(2)):
                _middle_seeds.append(seed)
            seed += 1
        return _middle_seeds[number]


def sample_problem(kind: str, number: int) -> dict[str, Any]:
    """A problem from the project's own generator with the depot near the middle of the map."""
    if kind not in KINDS:
        raise ValueError(f"Unknown kind of problem {kind!r}; choose from {', '.join(KINDS)}")
    if not 0 <= number < SAMPLES:
        raise ValueError(f"The problem number must be between 0 and {SAMPLES - 1}")
    customers, orders = KINDS[kind]
    return {**generate_instance(customers, _sample_seed(number), orders=orders), "name": f"{kind} #{number}"}


def _number(value: Any, low: float, high: float, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{what} must be a number from {low:g} to {high:g}")
    return value


def _field(data: Any, name: str, kind: type, what: str) -> Any:
    value = data.get(name) if isinstance(data, dict) else None
    if not isinstance(value, kind):
        raise ValueError(f'{what} needs "{name}" (a {"list" if kind is list else "text"})')
    return value


def check_problem(data: Any) -> dict[str, Any]:
    """The same layout as this project's problems: customers[0] is the depot, the others are numbered
    1, 2, 3, ... and list their assigned_boxes. Anything else in the data is left out."""
    customers = _field(data, "customers", list, "The problem")
    boxes = _field(data, "boxes", list, "The problem")
    if not 2 <= len(customers) - 1 <= MAX_CUSTOMERS:
        raise ValueError(f"The problem needs a depot and 2 to {MAX_CUSTOMERS} customers")
    if len(boxes) > MAX_CUSTOMERS * MAX_BOXES:
        raise ValueError("The problem has too many boxes")
    if data.get("container", CONTAINER) != CONTAINER:
        raise ValueError("Only one truck size is supported, because the networks know no other: "
                         + " x ".join(f"{CONTAINER[k]:g}" for k in "LWH") + " mm")

    sizes = {}
    for b in boxes:
        box_id = _field(b, "box_id", str, "Every box")
        if box_id in sizes:
            raise ValueError(f"Box {box_id!r} is listed twice")
        sizes[box_id] = {"box_id": box_id, **{k: _number(b.get(k), SMALLEST_BOX, max(CONTAINER.values()), f"The {k} of box {box_id!r} (mm)")
                                             for k in ("length", "width", "height")}}
    clean, free = [], set(sizes)
    for i, c in enumerate(customers):
        who = f"Customer {i}" if i else "The depot (the first in the list)"
        own = _field(c, "assigned_boxes", list, who) if i or (isinstance(c, dict) and c.get("assigned_boxes")) else []
        number = c.get("customer_id") if isinstance(c, dict) else None
        if type(number) is not int or number != i:
            raise ValueError(f"{who} must have customer_id {i}: the customers are numbered 1, 2, 3, ... in order")
        if bool(i) != (0 < len(own) <= MAX_BOXES):
            raise ValueError(f"{who} must have 1 to {MAX_BOXES} boxes" if i else f"{who} can't have boxes")
        for box_id in own:
            if not isinstance(box_id, str) or box_id not in free:
                raise ValueError(f"{who}: box {box_id!r} doesn't exist or is already in another order")
            free.remove(box_id)
        if i and not fits_best_of_4(CONTAINER, [sizes[b] for b in own]):
            raise ValueError(f"{who}: the packer can't load this order in an empty truck")
        clean.append({"customer_id": i, "x": _number(c.get("x"), 0, GRID, f"{who}: x"), "y": _number(c.get("y"), 0, GRID, f"{who}: y"),
                      "is_depot": not i, "assigned_boxes": list(own)})
    if free:
        raise ValueError(f"Box {min(free)!r} belongs to no customer")
    name = data.get("name")
    return {"name": name[:80] if isinstance(name, str) and name else "uploaded problem", "num_customers": len(clean) - 1,
            "container": dict(CONTAINER), "customers": clean, "boxes": list(sizes.values())}


# --- the network --------------------------------------------------------------------------------

def choose_network(inst: Instance, split: bool) -> tuple[str, list[str]]:
    """The network trained on the most similar problems, and in what way this problem is different.
    When trucks come first and orders may be split: always the one network that can split. It uses fewer trucks
    on normal orders too (stage 5d), because it can fill the space left in a truck with part of an order."""
    n = len(inst.customer_ids)
    order = sum(b["length"] * b["width"] * b["height"] for own in inst.boxes.values() for b in own) / n
    order /= inst.container["L"] * inst.container["W"] * inst.container["H"]  # this problem's own truck
    if order > BETWEEN or (split and inst.goal == "trucks_then_distance"):
        name, trained, usual = "route_L20_split_1h" if split else "route_L20_whole_1h", 20, LARGE_ORDERS
    else:
        name, trained, usual = ("route_R20", 20, NORMAL_ORDERS) if n <= 35 else ("route_R50", 50, NORMAL_ORDERS)
    notes = []
    if n != trained:
        notes.append(f"This network was trained on problems with {trained} customers, not {n}.")
    if not usual[0] <= order <= usual[1]:
        notes.append(f"The average order fills {order:.1%} of a truck; this network was trained on about "
                     f"{usual[0]:.0%} to {usual[1]:.0%}.")
    return name, notes


@lru_cache(maxsize=None)
def _load(name: str, device: str) -> RouteNet:
    saved = torch.load(RESULTS / f"{name}.pt", map_location=device, weights_only=True)
    model = RouteNet(**saved["config"]).to(device).eval()
    model.load_state_dict(saved["state_dict"])
    return model


@torch.no_grad()
def network_plans(data: dict[str, Any], name: str, device: str, greedy: bool = True) -> list[list[list[Stop]]]:
    """One plan per starting customer, the best first by the problem's own goal. greedy=False samples the stops
    (with torch's random numbers), so that every call gives other plans."""
    with _network_lock:
        model = _load(name, device)
        check = SplitCompiledCheck() if model.split else CompiledCheck()
        fit = MLPCheck(RESULTS / "fit_mlp.npz", device=device)
        sim, _ = build_routes(model, InstanceBatch([data], device), check, fit, greedy)
        trucks, distance = sim.trucks[0].tolist(), sim.distance[0].tolist()
        trucks_first = data.get("goal") == "trucks_then_distance"
        order = sorted(range(len(distance)), key=lambda k: (trucks[k] if trucks_first else 0, distance[k]))
        plans = sim.routes()[0]
        return [plans[k] for k in order]


def _network(data: dict[str, Any], name: str, device: str) -> list[list[Stop]]:
    return network_plans(data, name, device)[0]


# --- solving ------------------------------------------------------------------------------------

def solve(data: dict[str, Any], method: str, split: bool = True, gens: int = 200, seed: int = 42,
          device: str = "cpu", limit: float | None = None) -> dict[str, Any]:
    """`data` must come from sample_problem, check_problem or the generator. gens and seed are only for
    the GAs. "seconds" is the search and its clean-up, without the final check. limit: after this many seconds
    the clean-up stops where it is (stage 6; the network's and savings' own routes are always finished first, and
    a GA stops after half the time). "gens" in the answer is the number of generations started."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {', '.join(METHODS)}")
    if method in GAS and not 1 <= gens <= MAX_GENS:
        raise ValueError(f"The number of generations must be between 1 and {MAX_GENS}")
    original, network, notes = Instance(data), None, []
    start = time.perf_counter()
    trips, data = direct_trips(original)  # stage 5: orders too big for one truck go out in full trucks first
    inst = Instance(data)
    if method == "network":
        network, notes = choose_network(inst, split)
        routes = _network(data, network, device)
    elif method == "savings":
        routes = savings(inst)
    else:
        config, decoder = GAConfig(gens=gens, seed=seed), SplitDecoder if split else WholeDecoder
        found = run_proposed(data, config, decoder, None if limit is None else start + GA_SHARE * limit)
        routes, gens = found["routes"], len(found["history"])
    routes = split_move(SplitDecoder(inst), two_opt(inst, routes), MAX_PARTS if split else 1,
                        None if limit is None else start + limit)
    routes = two_opt(inst, routes)
    routes = with_trips(trips, inst, routes)
    seconds = time.perf_counter() - start

    inst = original
    checked = evaluate_solution(inst, routes, allow_split=split or bool(trips))
    if checked["infeasible_routes"]:
        raise RuntimeError(f"{method} returned a truck that can't be loaded ({data['name']})")
    return {
        "problem": data["name"], "method": method, "split": split, "gens": gens if method in GAS else None,
        "network": network, "notes": notes, "seconds": seconds, "direct_trips": len(trips),
        **{k: checked[k] for k in ("total_distance", "trucks", "mean_fill", "split_customers", "extra_stops")},
        "routes": [_truck(inst, r) for r in checked["routes"]],
    }


def _truck(inst: Instance, route: dict[str, Any]) -> dict[str, Any]:
    stops, owner = [], {}
    for stop in route["route"]:
        cid = customer_of(stop)
        own = [b["box_id"] for b in inst.boxes[cid]]
        boxes = own if isinstance(stop, int) else list(stop[1])
        owner |= dict.fromkeys(boxes, cid)
        stops.append({"customer": cid, "boxes": boxes, "whole_order": len(boxes) == len(own)})
    return {"distance": route["distance"], "fill": route["fill"], "stops": stops,
            "boxes": [{**p, "customer": owner[p["box_id"]]} for p in route["placements"]]}


def warm_up() -> None:
    _sample_seed(SAMPLES - 1)
    for kind in KINDS:
        for split in (True, False):
            solve(sample_problem(kind, 0), "network", split)
    for method in METHODS:
        solve(sample_problem("L20", 0), method, gens=1)
