"""One problem in, one checked solution out: what the demo app and the API both call (stage 4).

  sample_problem   A problem from the project's own generator, by kind and number, with the depot near the middle.
  check_problem    Check a problem someone else wrote, and return a clean copy. ValueError says what is wrong.
  solve            Solve a problem with one method. The answer holds the routes and where every box goes.
  warm_up          Run every method once, so that the first real answer isn't slow.

Every method is used the way it was tested in stage 3 (scripts/run_split_test.py), clean-up included:
with splitting, the version the final test calls "with splitting"; without, the one ending in "+move".
Only the GAs' number of generations can differ. Every truck is confirmed by the original packer.

sample_problem and check_problem take rules=True for the realistic loading rules of stage 5 (weight, unloading order,
upright boxes, support from below, fragile boxes). The goal is then fewest trucks first, then the shortest distance.
solve needs no switch: the rules and the goal are part of the problem.

With a search time (solve(..., search=5)) a method makes and cleans up many plans until the time is over, and the
best one is the answer (the idea was tested in stage 7).
"""
from __future__ import annotations

import random
import threading
import time
from contextlib import nullcontext
from dataclasses import asdict
from functools import lru_cache
from itertools import accumulate
from pathlib import Path
from typing import Any, Iterator

import torch

from routing3l.compiled_check import CompiledCheck, SplitCompiledCheck
from routing3l.compiled_packer import fits_best_of_4, fits_route
from routing3l.ga_baseline_c import GAConfig
from routing3l.ga_proposed import run_proposed
from routing3l.heuristics import savings, two_opt
from routing3l.instances import CONTAINER, GRID, MAX_WEIGHT, Instance, generate_instance, make_realistic
from routing3l.packer import GENDREAU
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
# With a search time (settings from stage 7): the GA's share of it, how much savings plans vary, after how many
# generations without a better score the GA starts again, and how many of each start's plans may be cleaned up.
SEARCH_GA_SHARE, NOISE, PATIENCE, KEEP = 0.75, 0.5, 50, 100
SEARCH, MAX_SEARCH = 5.0, 10.0  # seconds per method in the demo and the API: the usual time, and the most they allow
STALE = 20  # stop early after this many rounds in a row without a new plan: a small problem runs out of them

MAX_CUSTOMERS, MAX_BOXES, SMALLEST_BOX = 50, 30, 10.0  # limits for other people's problems (boxes per order; mm)
# With the loading rules the time grows steeply with the boxes in one truck, so these limits are lower: boxes in all, and
# boxes that could share a truck by volume, smallest first. Sample problems reach 360 and about 180.
RULES_BOXES, RULES_TRUCK = 500, 200
# Average order, as a share of the truck: 0.03-0.08 in normal problems and 0.20-0.30 in large ones.
NORMAL_ORDERS, LARGE_ORDERS, BETWEEN = (0.025, 0.08), (0.20, 0.30), 0.12

# The network's loading check runs on several threads and must not be called twice at the same time.
_network_lock = threading.Lock()
# Searches with a fixed time take turns, and the clock starts when a turn does. Side by side in one Python process
# they slow each other down, and then the answers get worse.
_search_lock = threading.Lock()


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


def sample_problem(kind: str, number: int, rules: bool = False) -> dict[str, Any]:
    """A problem from the project's own generator with the depot near the middle of the map.
    rules=True: the same customers and boxes, with weights, fragile boxes and the loading rules."""
    if kind not in KINDS:
        raise ValueError(f"Unknown kind of problem {kind!r}; choose from {', '.join(KINDS)}")
    if not 0 <= number < SAMPLES:
        raise ValueError(f"The problem number must be between 0 and {SAMPLES - 1}")
    customers, orders = KINDS[kind]
    data = {**generate_instance(customers, _sample_seed(number), orders=orders), "name": f"{kind} #{number}"}
    return make_realistic(data) if rules else data


def _number(value: Any, low: float, high: float, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"{what} must be a number from {low:g} to {high:g}")
    return value


def _field(data: Any, name: str, kind: type, what: str) -> Any:
    value = data.get(name) if isinstance(data, dict) else None
    if not isinstance(value, kind):
        raise ValueError(f'{what} needs "{name}" (a {"list" if kind is list else "text"})')
    return value


def check_problem(data: Any, rules: bool = False) -> dict[str, Any]:
    """The same layout as this project's problems: customers[0] is the depot, the others are numbered
    1, 2, 3, ... and list their assigned_boxes. Anything else in the data is left out.

    rules=True adds the loading rules, and keeps each box's "weight" (kg) and "fragile" (true or false). Both may be
    missing: such a box weighs nothing and isn't fragile, and the copy's "notes" say how many there are. An order may
    then be too big for one truck (solve sends full trucks first), but every single box must fit an empty one.
    Without rules, "notes" is there only when the data has rules, to say that they aren't used."""
    customers = _field(data, "customers", list, "The problem")
    boxes = _field(data, "boxes", list, "The problem")
    if not 2 <= len(customers) - 1 <= MAX_CUSTOMERS:
        raise ValueError(f"The problem needs a depot and 2 to {MAX_CUSTOMERS} customers")
    if len(boxes) > MAX_CUSTOMERS * MAX_BOXES:
        raise ValueError("The problem has too many boxes")
    truck = data.get("container", CONTAINER)
    limit = truck.get("max_weight", MAX_WEIGHT) if isinstance(truck, dict) else None
    if not isinstance(truck, dict) or {k: v for k, v in truck.items() if k != "max_weight"} != CONTAINER:
        raise ValueError("Only one truck size is supported, because the networks know no other: "
                         + " x ".join(f"{CONTAINER[k]:g}" for k in "LWH") + " mm")
    if rules and limit != MAX_WEIGHT:
        raise ValueError(f"Only one weight limit is supported: max_weight must be {MAX_WEIGHT:g} (kg) or left out")
    truck = {**CONTAINER, "max_weight": MAX_WEIGHT} if rules else dict(CONTAINER)

    sizes = {}
    for b in boxes:
        box_id = _field(b, "box_id", str, "Every box")
        if box_id in sizes:
            raise ValueError(f"Box {box_id!r} is listed twice")
        sizes[box_id] = {"box_id": box_id, **{k: _number(b.get(k), SMALLEST_BOX, max(CONTAINER.values()), f"The {k} of box {box_id!r} (mm)")
                                             for k in ("length", "width", "height")}}
        if rules and "weight" in b:
            sizes[box_id]["weight"] = _number(b["weight"], 0, MAX_WEIGHT, f"The weight of box {box_id!r} (kg)")
        if rules and "fragile" in b:
            if not isinstance(b["fragile"], bool):
                raise ValueError(f'"fragile" of box {box_id!r} must be true or false')
            sizes[box_id]["fragile"] = b["fragile"]
        if rules and not fits_route(truck, [[sizes[box_id]]], GENDREAU):
            raise ValueError(f"Box {box_id!r} fits no empty truck under the loading rules")
    if rules:
        if len(sizes) > RULES_BOXES:
            raise ValueError(f"With the loading rules a problem can have at most {RULES_BOXES} boxes")
        volumes = accumulate(sorted(b["length"] * b["width"] * b["height"] for b in sizes.values()))
        if sum(v <= CONTAINER["L"] * CONTAINER["W"] * CONTAINER["H"] for v in volumes) > RULES_TRUCK:
            raise ValueError(f"The boxes are too small for the loading rules: more than {RULES_TRUCK} could share one truck")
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
        if i and not rules and not fits_best_of_4(CONTAINER, [sizes[b] for b in own]):
            raise ValueError(f"{who}: the packer can't load this order in an empty truck")
        clean.append({"customer_id": i, "x": _number(c.get("x"), 0, GRID, f"{who}: x"), "y": _number(c.get("y"), 0, GRID, f"{who}: y"),
                      "is_depot": not i, "assigned_boxes": list(own)})
    if free:
        raise ValueError(f"Box {min(free)!r} belongs to no customer")
    name = data.get("name")
    problem = {"name": name[:80] if isinstance(name, str) and name else "uploaded problem", "num_customers": len(clean) - 1,
               "container": truck, "customers": clean, "boxes": list(sizes.values())}
    if rules:
        problem |= {"rules": asdict(GENDREAU), "goal": "trucks_then_distance"}
        missing = {k: sum(k not in b for b in sizes.values()) for k in ("weight", "fragile")}
        problem["notes"] = [f"{missing[k]} of {len(sizes)} boxes {what}" for k, what in
                          (("weight", 'have no "weight", so they count as 0 kg.'),
                           ("fragile", 'have no "fragile", so they count as not fragile.')) if missing[k]]
    elif data.get("rules") is not None:
        problem["notes"] = ["This problem comes with loading rules, but they were switched off."]
    return problem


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
def network_plans(data: dict[str, Any], name: str, device: str, greedy: bool = True,
                  generator: torch.Generator | None = None) -> list[list[list[Stop]]]:
    """One plan per starting customer, the best first by the problem's own goal. greedy=False samples the stops
    (with `generator`, or else torch's own random numbers), so that every call gives other plans."""
    with _network_lock:
        model = _load(name, device)
        check = SplitCompiledCheck() if model.split else CompiledCheck()
        fit = MLPCheck(RESULTS / "fit_mlp.npz", device=device)
        sim, _ = build_routes(model, InstanceBatch([data], device), check, fit, greedy, generator)
        trucks, distance = sim.trucks[0].tolist(), sim.distance[0].tolist()
        trucks_first = data.get("goal") == "trucks_then_distance"
        order = sorted(range(len(distance)), key=lambda k: (trucks[k] if trucks_first else 0, distance[k]))
        plans = sim.routes()[0]
        return [plans[k] for k in order]


def _network(data: dict[str, Any], name: str, device: str) -> list[list[Stop]]:
    return network_plans(data, name, device)[0]


# --- solving ------------------------------------------------------------------------------------

def _clean_up(decoder: SplitDecoder, routes: list[list[Stop]], split: bool, deadline: float | None) -> list[list[Stop]]:
    routes = split_move(decoder, two_opt(decoder.inst, routes), MAX_PARTS if split else 1, deadline)
    return two_opt(decoder.inst, routes)


def _same(routes: list[list[Stop]]) -> frozenset:
    """Equal for two plans with the same trucks, in whatever order the trucks are listed."""
    return frozenset(map(tuple, routes))


class _Search:
    """Many plans, each one cleaned up; the best by the problem's own goal is the answer. Stops at `end`
    (a time.perf_counter() value), but always makes the first round of plans and at least starts on cleaning one."""

    def __init__(self, data: dict[str, Any], split: bool, seed: int, start: float, seconds: float) -> None:
        self.data, self.split, self.seed = data, split, seed
        self.end, self.ga_end = start + seconds, start + SEARCH_GA_SHARE * seconds
        self.decoder = SplitDecoder(Instance(data))
        self.inst, self.gens = self.decoder.inst, 0
        self.best: list[list[Stop]] | None = None
        self.cleaned: set[frozenset] = set()

    def late(self) -> bool:
        return time.perf_counter() > self.end

    def key(self, routes: list[list[Stop]]) -> tuple[float, ...]:
        distance = self.decoder.distance(routes)
        return (len(routes), distance) if self.inst.goal == "trucks_then_distance" else (distance, len(routes))

    def run(self, rounds: Iterator[list[list[list[Stop]]]]) -> list[list[Stop]]:
        stale = 0
        for plans in rounds:
            before = len(self.cleaned)
            for routes in plans:
                if self.best is not None and self.late():
                    return self.best
                if (same := _same(routes)) in self.cleaned:
                    continue
                self.cleaned.add(same)
                routes = _clean_up(self.decoder, routes, self.split, self.end)
                if self.best is None or self.key(routes) < self.key(self.best):
                    self.best = routes
            stale = 0 if len(self.cleaned) > before else stale + 1
            if stale == STALE or self.late():
                break
        return self.best

    # Rounds of plans, each round best first. The network and savings begin with the plan solve() makes without a
    # search time, so if there is time to clean up that one, the answer can't be worse than without a search.

    def network(self, name: str, device: str) -> Iterator[list]:
        generator = torch.Generator(device).manual_seed(self.seed)
        yield network_plans(self.data, name, device)
        while True:
            yield network_plans(self.data, name, device, False, generator)

    def savings(self) -> Iterator[list]:
        rng = random.Random(self.seed)
        yield [savings(self.inst)]
        while True:
            plans = []
            for _ in self.inst.customer_ids:
                if self.late():
                    break
                plans.append(savings(self.inst, NOISE, rng))
            yield sorted(plans, key=self.key)

    def ga(self) -> Iterator[list]:
        """One round: the best plans of as many starts as fit in the GA's share of the time."""
        pool: dict[frozenset, list[list[Stop]]] = {}
        starts = stale = 0
        while not starts or (stale < STALE and time.perf_counter() < self.ga_end):
            found = run_proposed(self.data, GAConfig(gens=1_000_000, seed=1000 * self.seed + starts),
                                 SplitDecoder if self.split else WholeDecoder, self.ga_end, plain=True, keep=KEEP,
                                 patience=PATIENCE)
            before = len(pool)
            for routes in found["plans"]:
                pool.setdefault(_same(routes), routes)
            starts, stale = starts + 1, 0 if len(pool) > before else stale + 1
            self.gens += len(found["history"])
        yield sorted(pool.values(), key=self.key)


def solve(data: dict[str, Any], method: str, split: bool = True, gens: int = 200, seed: int = 42,
          device: str = "cpu", limit: float | None = None, search: float | None = None) -> dict[str, Any]:
    """`data` must come from sample_problem, check_problem or the generator. gens and seed are only for
    the GAs, unless there is a search time. "seconds" is the search and its clean-up, without the final check.
    "gens" in the answer is the number of generations started.

    limit: after this many seconds the clean-up stops where it is (stage 6; the network's and savings' own routes
    are always finished first, and a GA stops after half the time).

    search: spend this many seconds on many plans instead of one (see _Search). Then `seed` counts for every method
    and `gens` for none. How many plans fit in the time depends on the computer, so answers can differ a little
    from run to run. Making one round of plans can't be stopped halfway, so it may take slightly longer.
    Searches in the same process wait for each other; "seconds" doesn't count the waiting."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {', '.join(METHODS)}")
    if method in GAS and not 1 <= gens <= MAX_GENS:
        raise ValueError(f"The number of generations must be between 1 and {MAX_GENS}")
    if search is not None and (limit is not None or not 0 < search < float("inf")):
        raise ValueError("The search time must be above 0 seconds, and can't be combined with a limit")
    original, network, notes = Instance(data), None, []
    with _search_lock if search is not None else nullcontext():
        start = time.perf_counter()
        trips, data = direct_trips(original)  # stage 5: orders too big for one truck go out in full trucks first
        inst = Instance(data)
        if method == "network":
            network, notes = choose_network(inst, split)
        if search is not None:
            many = _Search(data, split, seed, start, search)
            routes = many.run(many.network(network, device) if network else many.savings() if method == "savings" else many.ga())
            gens = many.gens
        elif method == "network":
            routes = _network(data, network, device)
        elif method == "savings":
            routes = savings(inst)
        else:
            config, decoder = GAConfig(gens=gens, seed=seed), SplitDecoder if split else WholeDecoder
            found = run_proposed(data, config, decoder, None if limit is None else start + GA_SHARE * limit)
            routes, gens = found["routes"], len(found["history"])
        if search is None:
            routes = _clean_up(SplitDecoder(inst), routes, split, None if limit is None else start + limit)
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
        solve(sample_problem("R20", 0, rules=True), method, gens=1)
