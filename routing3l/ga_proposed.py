"""The dissertation's proposed model, adapted so 3D loading limits each truck.

Ported from Dissertation-3L-SDVRP@11599cf (comparison_models/proposed_model). Like baseline C it
searches over orderings of all customers, but it also
  - tries several ways of cutting the best 35% of orderings into trucks ("adaptive splits"),
  - merges tiny routes into a neighbour and moves single customers between neighbouring trucks,
  - mixes four mutations (swap, insertion, 2-opt reversal, route balance),
  - scores more than distance: emptier, uneven and tiny trucks cost extra (see ``_score``).

Unchanged: all of those steps, their order, their weights and their thresholds (the settings the
original uses below 150 customers).

Changed: what limits a truck. The original allows 48 boxes, then checks the loading. Here the limit
is a replaceable part:
  BoxLimit     the original rule. Only used to check this port against the original code.
  PackerLimit  a truck is full when the packer cannot load the next customer. Where the original
               uses the number 48, this uses the average number of boxes in that ordering's full
               trucks. "5 boxes fewer" (one of the adaptive splits) still means that. "5 boxes
               more" and the 8-14% overfilling it sometimes tries cannot exist, because
               nothing more fits, so those options fall back to the packer's limit.
  SplitLimit   PackerLimit with split delivery (stage 3): a full truck may take part of the next
               order (routing3l/split.py). The "5 boxes more" option is then the cut without splitting.

The score is the model's own, so it may accept longer routes for fuller trucks. Comparisons with
other methods use the distance and trucks from evaluate_solution, not this score.

Two options for the hybrid test (stage 7). Both are off by default, and then nothing changes:
  plain  score only the problem's own goal: distance, or fewest trucks and then distance. The evenness
         terms were weighted for the dissertation's distances. On the published problems they weigh about
         as much as the distance.
  seeds  finished plans to start from, in place of random orderings. An ordering alone doesn't say where
         each truck ends or how an order is split, so a seed's ordering also remembers its own trucks. A
         child made from it is cut into trucks as usual.
"""
from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable, NamedTuple, Sequence

from routing3l import packer
from routing3l.ga_baseline_c import GAConfig, PackingDecoder, order_crossover, tournament_select
from routing3l.instances import Instance
from routing3l.solution import customer_of, evaluate_solution, route_boxes, route_distance
from routing3l.split import SplitDecoder

Route = list[int]

PENALTY_INFEASIBLE, PENALTY_UNPACKED_BOX = 10_000, 100
PENALTY_ROUTE, PENALTY_TINY_ROUTE, PENALTY_OVERFLOW_ROUTE = 60, 180, 120
WEIGHT_FILL_STD, WEIGHT_FILL_RANGE, WEIGHT_BOX_BALANCE = 360, 260, 5
REWARD_FILL, REWARD_MERGED_ROUTE = 4_200, 60
TINY_CUSTOMERS, TINY_FILL = 2, 0.06
SPLIT_OFFSETS, OVERFLOW_RATIO = (-5, 0, 5), 0.08
FINAL_OFFSET, FINAL_OVERFLOW_RATIO = 8, 0.14
ADAPTIVE_FRACTION, ADAPTIVE_MIN = 0.35, 12
MAX_CANDIDATES, MAX_RELOCATIONS = 4, 6
# Stage 5 goal "trucks_then_distance": a truck outweighs any distance, an overfull truck outweighs any truck.
TRUCK_FIRST, INFEASIBLE_FIRST = 1_000_000, 100_000_000
MAX_LONGER = 1.02             # a relocation may lengthen the routes by at most 2%
FINAL_MAX_LONGER = 1.01
ROUTE_BALANCE_PROB = 0.08


class Loaded(NamedTuple):
    """What the packer says about one route."""
    feasible: bool
    boxes: int
    packed: int
    fill: float


class BoxLimit:
    """The original rule: at most `limit` boxes per truck."""

    def __init__(self, inst: Instance, limit: int = 48) -> None:
        self.inst, self.limit = inst, limit
        self.count = {c: len(inst.boxes[c]) for c in inst.customer_ids}

    def boxes(self, route: Route) -> int:
        return sum(self.count[c] for c in route)

    def split(self, order: Route, offset: int) -> int:
        """The number of boxes that counts as a full truck."""
        return max(1, self.limit + offset)

    def cut(self, order: Route, offset: int, stretch: float = 0.0, max_distance: float | None = None) -> list[Route]:
        """Cut an ordering into trucks. With max_distance, also cut long routes that are at least half full."""
        cap = max(1, int(round(self.split(order, offset) * (1 + stretch))))
        routes: list[Route] = []
        current: Route = []
        load = 0
        for c in order:
            if current and (load + self.count[c] > cap or self._too_long(current, c, load, cap, max_distance)):
                routes.append(current)
                current, load = [], 0
            current = current + [c]
            load += self.count[c]
        return routes + [current] if current else routes

    def _too_long(self, current: Route, c: int, load: int, full: int, max_distance: float | None) -> bool:
        return (max_distance is not None and load >= max(1, int(full * 0.5))
                and route_distance(self.inst, current + [c]) > max_distance)

    def whole(self, order: Route) -> list[Route]:
        """The cut that never splits an order."""
        return self.cut(order, 0)

    def join(self, first: Route, second: Route) -> Route:
        return first + second

    def may_merge(self, route: Route, split: int) -> bool:
        return self.boxes(route) <= max(1, int(round(split * (1 + OVERFLOW_RATIO))))

    def overflows(self, route: Route, split: int) -> bool:
        return self.boxes(route) > split

    def fill_base(self, split: int) -> int:
        return max(1, int(round(split * (1 + OVERFLOW_RATIO))))


class PackerLimit(BoxLimit):
    """A truck is full when the packer cannot load the next customer."""

    def __init__(self, inst: Instance, decoder: PackingDecoder) -> None:
        super().__init__(inst)
        self.decoder = decoder
        self.typical: dict[tuple[int, ...], int] = {}

    def split(self, order: Route, offset: int) -> int:
        key = tuple(order)
        if key not in self.typical:
            routes = self.decoder.decode(order)
            full = routes[:-1] or routes  # the last truck only takes what is left
            self.typical[key] = round(sum(map(self.boxes, full)) / len(full))
        return max(1, self.typical[key] + min(offset, 0))

    def cut(self, order: Route, offset: int, stretch: float = 0.0, max_distance: float | None = None) -> list[Route]:
        if offset >= 0 and max_distance is None:
            return self.decoder.decode(order)
        split = self.split(order, offset)
        routes: list[Route] = []
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and self.decoder.fits(order[start:end + 1]):
                end += 1
            # Leave room for `offset` boxes, but only in trucks that are really full.
            cap = self.boxes(order[start:end]) + (min(offset, 0) if end < len(order) else 0)
            stop, load = start + 1, self.count[order[start]]
            while (stop < end and load + self.count[order[stop]] <= cap
                   and not self._too_long(order[start:stop], order[stop], load, split, max_distance)):
                load += self.count[order[stop]]
                stop += 1
            routes.append(order[start:stop])
            start = stop
        return routes

    def may_merge(self, route: Route, split: int) -> bool:
        return self.decoder.fits(route)

    def overflows(self, route: Route, split: int) -> bool:
        return False

    def fill_base(self, split: int) -> int:
        return split


class SplitLimit(PackerLimit):
    """Like PackerLimit, but a truck may carry part of an order, so routes hold stops (solution.py)."""

    def boxes(self, route: Route) -> int:
        return sum(len(self.decoder.boxes(s)) for s in route)

    def cut(self, order: Route, offset: int, stretch: float = 0.0, max_distance: float | None = None) -> list[Route]:
        if offset > 0 and max_distance is None:
            return self.whole(order)
        return super().cut(order, offset, stretch, max_distance)

    def whole(self, order: Route) -> list[Route]:
        return self.decoder.decode_whole(order)

    def join(self, first: Route, second: Route) -> Route:
        """If both carry boxes of the same customer, deliver them in one stop."""
        route, at = list(first), {customer_of(s): i for i, s in enumerate(first)}
        for stop in second:
            c = customer_of(stop)
            if c in at:
                route[at[c]] = self.decoder.stop(c, self.decoder.boxes(route[at[c]]) + self.decoder.boxes(stop))
            else:
                route.append(stop)
        return route


@dataclass(frozen=True)
class Partition:
    """An ordering cut into trucks, with everything the score needs."""
    routes: tuple[tuple[int, ...], ...]
    loads: tuple[Loaded, ...]
    distance: float
    infeasible: int
    unpacked: int
    tiny: int
    fill_avg: float
    fill_min: float
    fill_std: float
    fill_range: float
    box_balance: float
    merged: int = 0
    overflow: int = 0

    @property
    def lists(self) -> list[Route]:
        return [list(r) for r in self.routes]


def _spread(fills: list[float]) -> tuple[float, float]:
    avg = sum(fills) / len(fills)
    return avg, (sum((f - avg) ** 2 for f in fills) / len(fills)) ** 0.5


def _uneven(tiny: int, fill_std: float, fill_min: float, fill_avg: float) -> bool:
    return tiny > 0 or fill_std > 0.018 or fill_min < max(0.0, fill_avg - 0.018)


class ProposedGA:
    def __init__(self, inst: Instance, limit: BoxLimit, load: Callable[[Route], Loaded], config: GAConfig,
                 plain: bool = False, seeds: Sequence[list[Route]] = ()) -> None:
        self.inst, self.limit, self.config, self.plain = inst, limit, config, plain
        self.plans: dict[tuple[int, ...], list[list[Route]]] = {}  # a seed's ordering -> its own trucks
        for routes in seeds:
            order = tuple(dict.fromkeys(customer_of(stop) for r in routes for stop in r))
            self.plans.setdefault(order, []).append(routes)
        self.rng = random.Random(config.seed)
        self._load_route = load
        self.loads: dict[tuple[int, ...], Loaded] = {}
        self.fast_cache: dict[tuple[int, ...], tuple[float, Partition]] = {}
        self.adaptive_cache: dict[tuple[int, ...], tuple[float, Partition]] = {}

    # --- scoring -------------------------------------------------------------------------

    def load(self, route: Route) -> Loaded:
        key = tuple(route)
        if key not in self.loads:
            self.loads[key] = self._load_route(route)
        return self.loads[key]

    def evaluate(self, routes: list[Route], split: int | None = None, merged: int = 0) -> tuple[float, Partition]:
        """Score a set of routes. Without `split`, overfull trucks are not counted (as in the original)."""
        loads = [self.load(r) for r in routes]
        fills = [x.fill for x in loads]
        avg, std = _spread(fills)
        mean_boxes = sum(x.boxes for x in loads) / len(loads)
        p = Partition(
            routes=tuple(map(tuple, routes)), loads=tuple(loads),
            distance=sum(route_distance(self.inst, r) for r in routes),
            infeasible=sum(not x.feasible for x in loads),
            unpacked=max(0, sum(x.boxes for x in loads) - sum(x.packed for x in loads)),
            tiny=sum(self._is_tiny(r, x) for r, x in zip(routes, loads)),
            fill_avg=avg, fill_min=min(fills), fill_std=std, fill_range=max(fills) - min(fills),
            box_balance=sum(abs(x.boxes - mean_boxes) for x in loads),
            merged=merged, overflow=0 if split is None else sum(self.limit.overflows(r, split) for r in routes),
        )
        score = p.distance + INFEASIBLE_FIRST * p.infeasible if self.plain else self._score(p)
        if self.inst.goal == "trucks_then_distance":
            score += TRUCK_FIRST * len(p.routes) + INFEASIBLE_FIRST * p.infeasible
        return score, p

    @staticmethod
    def _is_tiny(route: Route, load: Loaded) -> bool:
        return len(route) <= TINY_CUSTOMERS or load.fill <= TINY_FILL

    @staticmethod
    def _score(p: Partition) -> float:
        return (p.distance + PENALTY_INFEASIBLE * p.infeasible + PENALTY_UNPACKED_BOX * p.unpacked
                + PENALTY_ROUTE * len(p.routes) + PENALTY_TINY_ROUTE * p.tiny + PENALTY_OVERFLOW_ROUTE * p.overflow
                + WEIGHT_FILL_STD * p.fill_std + WEIGHT_FILL_RANGE * p.fill_range + WEIGHT_BOX_BALANCE * p.box_balance
                - REWARD_MERGED_ROUTE * p.merged - REWARD_FILL * p.fill_avg)

    # --- ways of cutting an ordering into trucks --------------------------------------------

    def _distance_limit(self, order: Route, split: int) -> float:
        """15% more than an equal share of the giant tour."""
        trucks = max(1, round(self.limit.boxes(order) / max(1, split)))
        return route_distance(self.inst, order) / trucks * 1.15

    def candidates(self, order: Route) -> list[tuple[int, list[Route]]]:
        """Distinct (split, routes) options: each offset, with and without the distance limit."""
        most = len(self.limit.cut(order, 0)) + 1
        found, seen = [], set()
        for offset in SPLIT_OFFSETS:
            split = self.limit.split(order, offset)
            for options in ({}, {"stretch": OVERFLOW_RATIO, "max_distance": self._distance_limit(order, split)}):
                routes = self.limit.cut(order, offset, **options)
                key = tuple(map(tuple, routes))
                if key not in seen and len(routes) <= most:
                    seen.add(key)
                    found.append((split, routes))
        return found or [(self.limit.split(order, 0), self.limit.cut(order, 0))]

    def prescreen(self, options: list[tuple[int, list[Route]]]) -> list[tuple[int, list[Route], bool]]:
        """Drop clearly worse options using box counts only. The flag says whether to try relocations."""
        if len(options) <= 1:
            return [(split, routes, False) for split, routes in options]
        rated = []
        for split, routes in options:
            fills = [min(1.0, self.limit.boxes(r) / self.limit.fill_base(split)) for r in routes]
            avg, std = _spread(fills)
            tiny = sum(len(r) <= TINY_CUSTOMERS or f <= TINY_FILL for r, f in zip(routes, fills))
            over = sum(self.limit.overflows(r, split) for r in routes)
            rated.append((len(routes), tiny, over, std, -min(fills), -avg, split, routes))
        fewest, tiniest, evenest, fullest = (min(x[i] for x in rated) for i in (0, 1, 3, 4))
        kept = [x for x in rated if x[0] <= fewest + 1 and x[1] <= tiniest + 1
                and not (x[3] > evenest + 0.08 and -x[4] < -fullest - 0.08)] or rated
        kept.sort(key=lambda x: x[:6])
        return [(x[6], x[7], _uneven(x[1], x[3], -x[4], -x[5])) for x in kept[:MAX_CANDIDATES]]

    # --- repairs -----------------------------------------------------------------------------

    def merge_tiny(self, routes: list[Route], split: int) -> tuple[list[Route], int]:
        """While the first tiny route can join a neighbour and the score improves, merge them."""
        merged = 0
        while len(routes) > 1 or merged:
            score, now = self.evaluate(routes, split, merged)
            tiny = next((i for i, r in enumerate(routes) if self._is_tiny(r, self.load(r))), None)
            if tiny is None:
                break
            best = None
            for other in (tiny - 1, tiny + 1):
                if not 0 <= other < len(routes):
                    continue
                joined = self.limit.join(routes[other], routes[tiny])
                if not self.limit.may_merge(joined, split):
                    continue
                option = [joined if i == other else r for i, r in enumerate(routes) if i != tiny]
                new_score, new = self.evaluate(option)
                if new.infeasible or not (new.fill_min >= now.fill_min or new.distance <= now.distance * 1.03):
                    continue
                if new_score < score - 1e-6 and (best is None or new_score < best[0]):
                    best = (new_score, option)
            if best is None:
                break
            routes, merged = best[1], merged + 1
        return routes, merged

    def relocate(self, routes: list[Route], split: int, merged: int) -> tuple[list[Route], int]:
        """Up to 6 times, move one customer between the emptiest truck and a neighbour if the score improves."""
        if len(routes) < 2:
            return routes, 0
        score, now = self.evaluate(routes, split, merged)
        if not _uneven(now.tiny, now.fill_std, now.fill_min, now.fill_avg):
            return routes, 0
        extra = 0
        for _ in range(MAX_RELOCATIONS):
            if len(routes) < 2:
                break
            weak = min(range(len(routes)), key=lambda i: (now.loads[i].fill, len(routes[i]), now.loads[i].boxes))
            best = None
            for other in (weak - 1, weak + 1):
                if not 0 <= other < len(routes):
                    continue
                moves = [(weak, other, c) for c in self._movable(routes[weak])] if len(routes[weak]) > 1 else []
                moves += [(other, weak, c) for c in self._movable(routes[other])]
                for giver, taker, c in moves:
                    option = [r[:] for r in routes]
                    option[giver].remove(c)
                    if giver > taker:
                        option[taker] = self.limit.join(option[taker], [c])
                    else:
                        option[taker] = self.limit.join([c], option[taker])
                    option = [r for r in option if r]
                    gone = merged + len(routes) - len(option)
                    new_score, new = self.evaluate(option, split, gone)
                    if (new.infeasible > now.infeasible or new.distance > now.distance * MAX_LONGER
                            or new.overflow > now.overflow + 1):
                        continue
                    fuller = (len(new.routes) < len(now.routes) or new.fill_min > now.fill_min + 1e-6
                              or new.fill_std < now.fill_std - 1e-6)
                    if (fuller or self.plain) and new_score < score - 1e-6 and (best is None or new_score < best[0]):
                        best = (new_score, option, new, gone)
            if best is None:
                break
            score, routes, now, gone = best
            extra = max(0, gone - merged)
        return routes, extra

    @staticmethod
    def _movable(route: Route) -> list[int]:
        """First, last and middle customer."""
        return list(dict.fromkeys([route[0], route[-1], route[len(route) // 2]]))

    # --- evaluating an ordering -----------------------------------------------------------------

    def fast(self, order: Route) -> tuple[float, Partition]:
        key = tuple(order)
        if key not in self.fast_cache:
            split = self.limit.split(order, 0)
            options = [self.limit.cut(order, 0), *self.plans.get(key, ())]
            self.fast_cache[key] = min((self.evaluate(routes, split) for routes in options), key=lambda r: r[0])
        return self.fast_cache[key]

    def adaptive(self, order: Route) -> tuple[float, Partition]:
        key = tuple(order)
        if key not in self.adaptive_cache:
            results = []
            own = [(self.limit.split(order, 0), routes, True) for routes in self.plans.get(key, ())]
            for split, routes, uneven in self.prescreen(self.candidates(order)) + own:
                routes, merged = self.merge_tiny(routes, split)
                if uneven:
                    routes, extra = self.relocate(routes, split, merged)
                    merged += extra
                results.append(self.evaluate(routes, split, merged))
            self.adaptive_cache[key] = min(results, key=lambda r: r[0])
        return self.adaptive_cache[key]

    def refine(self, order: Route) -> tuple[float, Partition]:
        """One last, more aggressive attempt on the best ordering."""
        split = self.limit.split(order, FINAL_OFFSET)
        routes = self.limit.cut(order, FINAL_OFFSET, FINAL_OVERFLOW_RATIO, self._distance_limit(order, split))
        routes, merged = self.merge_tiny(routes, split)
        routes, extra = self.relocate(routes, split, merged)
        return self.evaluate(routes, split, merged + extra)

    # --- search -----------------------------------------------------------------------------------

    def mutate(self, order: Route) -> Route:
        rng, prob, n = self.rng, self.config.mut_prob, len(order)
        if rng.random() < ROUTE_BALANCE_PROB:
            return self._balance(order) if rng.random() < prob else order
        kind = rng.random()
        if rng.random() >= prob:
            return order
        i, j = rng.sample(range(n), 2)
        if kind < 0.42:
            order[i], order[j] = order[j], order[i]
        elif kind < 0.76:
            order.insert(j, order.pop(i))
        else:
            i, j = sorted((i, j))
            order[i:j + 1] = order[i:j + 1][::-1]
        return order

    def _balance(self, order: Route) -> Route:
        """Move a customer from a fuller neighbouring truck into the one with the fewest customers."""
        routes = self.limit.whole(order)
        if len(routes) < 2:
            return order

        def size(i: int) -> tuple[int, int]:
            return len(routes[i]), self.limit.boxes(routes[i])

        small = min(range(len(routes)), key=size)
        donor = max((i for i in (small - 1, small + 1) if 0 <= i < len(routes)), key=size)
        giver, taker = routes[donor], routes[small]
        box_gap = self.limit.boxes(giver) - self.limit.boxes(taker)
        if len(giver) <= 1 or (len(giver) - len(taker) < 2
                               and box_gap < max(6, int(self.limit.split(order, 0) * 0.20))):
            return order
        choices = [giver[0], giver[-1]]
        if len(giver) >= 5 and self.rng.random() < 0.25 and giver[len(giver) // 2] not in choices:
            choices.append(giver[len(giver) // 2])
        moved = self.rng.choice(choices)
        rest = [c for c in order if c != moved]
        rest.insert(rest.index(taker[0]) if donor < small else rest.index(taker[-1]) + 1, moved)
        return rest

    def run(self, deadline: float | None = None, patience: int | None = None) -> dict[str, Any]:
        """After `deadline` (a time.perf_counter() value) stop, also in the middle of a generation, and return the
        best ordering so far. At least one ordering is always scored. patience: also stop after this many generations
        without a better score."""
        cfg, rng, ids = self.config, self.rng, self.inst.customer_ids
        start = time.perf_counter()

        def late() -> bool:
            return deadline is not None and time.perf_counter() > deadline

        population = [rng.sample(ids, len(ids)) for _ in range(cfg.pop_size - 2)] + [ids[:], ids[::-1]]
        population = [list(o) for o in self.plans] + population[len(self.plans):]
        best_score, best_order = float("inf"), ids[:]
        history, history_seconds = [], []
        refined = min(cfg.pop_size, max(ADAPTIVE_MIN, int(round(cfg.pop_size * ADAPTIVE_FRACTION))))
        for _ in range(cfg.gens):
            ranked = []
            for o in population:
                if ranked and late():
                    break
                ranked.append((self.fast(o)[0], o))
            ranked.sort(key=lambda x: x[0])
            for i, (_, o) in enumerate(ranked[:refined]):
                if late():
                    break
                ranked[i] = (self.adaptive(o)[0], o)
            ranked.sort(key=lambda x: x[0])
            if ranked[0][0] < best_score:
                best_score, best_order = ranked[0][0], ranked[0][1][:]
            history.append(best_score)
            history_seconds.append(round(time.perf_counter() - start, 3))
            if late() or (patience is not None and len(history) > patience and best_score == history[-1 - patience]):
                break

            scores, orders = [s for s, _ in ranked], [o for _, o in ranked]
            population = [o[:] for o in orders[:max(4, int(0.05 * cfg.pop_size))]]
            while len(population) < cfg.pop_size:
                a = tournament_select(rng, orders, scores, cfg.tournament_k)
                b = tournament_select(rng, orders, scores, cfg.tournament_k)
                child = order_crossover(rng, a, b) if rng.random() < cfg.cx_prob else a[:]
                population.append(self.mutate(child))

        if late():  # no time for the last attempts: keep the best score this ordering already has
            key = tuple(best_order)
            score, best = min((cache[key] for cache in (self.fast_cache, self.adaptive_cache) if key in cache), key=lambda x: x[0])
            return self._result(score, best, history, history_seconds, start)
        score, best = self.adaptive(best_order)
        new_score, new = self.refine(best_order)
        if new_score < score and (
                self.plain or self.inst.goal == "trucks_then_distance"
                or (len(new.routes) < len(best.routes) and new.distance <= best.distance * 1.01)
                or (new.fill_min > best.fill_min + 1e-6 and new.distance <= best.distance * FINAL_MAX_LONGER)
                or new.distance <= best.distance):
            score, best = new_score, new
        return self._result(score, best, history, history_seconds, start)

    def best_plans(self, count: int) -> list[list[Route]]:
        """The best different plans of the whole run, best first."""
        found = sorted((r for cache in (self.adaptive_cache, self.fast_cache) for r in cache.values()), key=lambda r: r[0])
        return [[list(r) for r in routes] for routes in list(dict.fromkeys(p.routes for _, p in found))[:count]]

    @staticmethod
    def _result(score: float, best: Partition, history: list[float], history_seconds: list[float], start: float) -> dict[str, Any]:
        return {"best_score": score, "routes": best.lists, "history": history, "history_seconds": history_seconds,
                "runtime_seconds": time.perf_counter() - start}


def run_proposed(instance_data: dict[str, Any], config: GAConfig = GAConfig(),
                 make_decoder: Callable[[Instance], PackingDecoder] = PackingDecoder, deadline: float | None = None,
                 plain: bool = False, seeds: Sequence[list[Route]] = (), keep: int = 0,
                 patience: int | None = None) -> dict[str, Any]:
    """Run the adapted model on one instance; the result is checked by evaluate_solution, as for run_ga.

    With make_decoder=SplitDecoder (routing3l/split.py) it may split orders. deadline and patience: see ProposedGA.run.
    plain and seeds (at most one population of plans): see the top of this file.
    keep: also return this many of the run's best plans, as "plans"."""
    inst = Instance(instance_data)
    decoder = make_decoder(inst)
    split = isinstance(decoder, SplitDecoder)
    if split:
        decoder.trucks_first = plain and inst.goal == "trucks_then_distance"
    if len(seeds) > config.pop_size:
        raise ValueError(f"{len(seeds)} seeds don't fit in a population of {config.pop_size}")
    truck = inst.container["L"] * inst.container["W"] * inst.container["H"]

    def volume(stop: int) -> float:
        return sum(b["length"] * b["width"] * b["height"] for b in route_boxes(inst, [stop]))

    def load(route: Route) -> Loaded:
        n = len(route_boxes(inst, route))
        # Routes that don't fit are only ever rejected, so how much of them fits doesn't matter.
        return Loaded(True, n, n, sum(map(volume, route)) / truck) if decoder.fits(route) else Loaded(False, n, 0, 0.0)

    calls, seconds = packer.STATS.calls, packer.STATS.seconds
    ga = ProposedGA(inst, (SplitLimit if split else PackerLimit)(inst, decoder), load, config, plain, seeds)
    result = ga.run(deadline, patience)
    calls, seconds = packer.STATS.calls - calls, packer.STATS.seconds - seconds
    checked = evaluate_solution(inst, result["routes"], allow_split=split)
    return {
        "method": "proposed_packer_limit",
        "instance": instance_data.get("name"),
        "config": asdict(config),
        "total_distance": checked["total_distance"],
        "trucks": checked["trucks"],
        "infeasible_routes": checked["infeasible_routes"],
        "mean_fill": checked["mean_fill"],
        "packer_calls": calls,
        "packer_seconds": seconds,
        "cache_hits": decoder.cache_hits,
        **result,
        **({"plans": ga.best_plans(keep)} if keep else {}),
    }
