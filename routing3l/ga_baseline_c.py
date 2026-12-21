"""Baseline C from the dissertation, adapted so 3D loading limits each truck.

Unchanged from Dissertation-3L-SDVRP@11599cf (comparison_models/baseline_c): a solution is
one ordering of all customers (a "giant tour"); order crossover, swap mutation, tournament
selection (k=3), elitism of max(4, 5% of population), population 80, 200 generations,
crossover 0.9, mutation 0.2, penalty 10,000 per infeasible route.

Changed: the decoder. The original cut the tour into a new route every 48 boxes. Here a
truck takes customers in tour order until the packer cannot load the next one, then a new
truck starts. Since every customer fits an empty truck on its own, every route is feasible,
so the penalty never applies; it is kept only to match the original scoring.

Randomness uses a per-run ``random.Random(seed)``, so parallel runs never share state.
"""

from __future__ import annotations

import random
import time
from dataclasses import asdict, dataclass
from typing import Any, Callable

from routing3l import packer
from routing3l.instances import Instance
from routing3l.solution import evaluate_solution, route_distance, route_stops

PENALTY_ALPHA = 10_000


@dataclass(frozen=True)
class GAConfig:
    pop_size: int = 80
    gens: int = 200
    cx_prob: float = 0.9
    mut_prob: float = 0.2
    tournament_k: int = 3
    seed: int = 42


def order_crossover(rng: random.Random, a: list[int], b: list[int]) -> list[int]:
    """Copy a random slice from parent a, fill the rest in parent b's order (unchanged logic)."""
    n = len(a)
    i, j = sorted(rng.sample(range(n), 2))
    child: list[int | None] = [None] * n
    child[i:j + 1] = a[i:j + 1]
    taken = set(a[i:j + 1])
    fill = iter(x for x in b if x not in taken)
    return [c if c is not None else next(fill) for c in child]


def swap_mutation(rng: random.Random, ind: list[int], prob: float) -> list[int]:
    if rng.random() < prob:
        i, j = rng.sample(range(len(ind)), 2)
        ind[i], ind[j] = ind[j], ind[i]
    return ind


def tournament_select(rng: random.Random, pop: list[list[int]], scores: list[float], k: int) -> list[int]:
    best = min((rng.randrange(len(pop)) for _ in range(k)), key=lambda i: scores[i])
    return pop[best]


class PackingDecoder:
    """Turns a customer ordering into routes, asking the packer whether each next customer fits.

    Results are cached by the exact route (customer order matters, because one of the
    packer's 4 orderings is the original box order)."""

    def __init__(self, inst: Instance, cache_limit: int = 500_000) -> None:
        self.inst = inst
        self.cache: dict[tuple[int, ...], bool] = {}
        self.cache_limit = cache_limit
        self.cache_hits = 0

    def fits(self, route: list[int]) -> bool:
        key = tuple(route)
        hit = self.cache.get(key)
        if hit is not None:
            self.cache_hits += 1
            return hit
        result = self._loads(route)
        if len(self.cache) >= self.cache_limit:
            self.cache.clear()
        self.cache[key] = result
        return result

    def _loads(self, route: list[int]) -> bool:
        return packer.pack_route(self.inst.container, route_stops(self.inst, route), self.inst.rules)["feasible"]

    def decode(self, order: list[int]) -> list[list[int]]:
        routes: list[list[int]] = []
        current: list[int] = []
        for cid in order:
            if current and not self.fits(current + [cid]):
                routes.append(current)
                current = [cid]
            else:
                current = current + [cid]
        if current:
            routes.append(current)
        return routes

    def decode_many(self, orders: list[list[int]]) -> list[list[list[int]]]:
        return [self.decode(o) for o in orders]


def score_routes(inst: Instance, decoder: PackingDecoder, routes: list[list[int]]) -> float:
    distance = sum(route_distance(inst, r) for r in routes)
    infeasible = sum(not decoder.fits(r) for r in routes)
    return distance + PENALTY_ALPHA * infeasible


def run_ga(
    instance_data: dict[str, Any],
    config: GAConfig = GAConfig(),
    make_decoder: Callable[[Instance], PackingDecoder] | None = None,
    method: str = "baseline_c_packing_decoder",
    allow_split: bool = False,
) -> dict[str, Any]:
    """Run baseline C on one instance; return the best solution, checked by evaluate_solution.

    make_decoder swaps in another decoder (routing3l/predict_decoder.py, or routing3l/split.py with
    allow_split); the GA itself is the same."""
    rng = random.Random(config.seed)
    inst = Instance(instance_data)
    decoder = (make_decoder or PackingDecoder)(inst)
    calls_before, seconds_before = packer.STATS.calls, packer.STATS.seconds
    start = time.perf_counter()

    ids = inst.customer_ids
    population = [rng.sample(ids, len(ids)) for _ in range(config.pop_size - 2)]
    population += [ids[:], ids[::-1]]

    best_score, best_order, history = float("inf"), ids[:], []
    history_seconds = []
    elite_count = max(4, int(0.05 * config.pop_size))
    for _ in range(config.gens):
        scores = [score_routes(inst, decoder, routes) for routes in decoder.decode_many(population)]
        ranked = sorted(range(len(population)), key=scores.__getitem__)
        if scores[ranked[0]] < best_score:
            best_score, best_order = scores[ranked[0]], population[ranked[0]][:]
        history.append(best_score)
        history_seconds.append(round(time.perf_counter() - start, 3))

        new_population = [population[i][:] for i in ranked[:elite_count]]
        while len(new_population) < config.pop_size:
            p1 = tournament_select(rng, population, scores, config.tournament_k)
            p2 = tournament_select(rng, population, scores, config.tournament_k)
            child = order_crossover(rng, p1, p2) if rng.random() < config.cx_prob else p1[:]
            new_population.append(swap_mutation(rng, child, config.mut_prob))
        population = new_population

    runtime = time.perf_counter() - start
    packer_calls = packer.STATS.calls - calls_before
    packer_seconds = packer.STATS.seconds - seconds_before
    routes = decoder.decode(best_order)
    checked = evaluate_solution(inst, routes, allow_split)  # independent re-check with the one packer
    return {
        "method": method,
        "instance": instance_data.get("name"),
        "config": asdict(config),
        "best_score": best_score,
        "total_distance": checked["total_distance"],
        "trucks": checked["trucks"],
        "infeasible_routes": checked["infeasible_routes"],
        "mean_fill": checked["mean_fill"],
        "routes": routes,
        "history": history,
        "history_seconds": history_seconds,
        "runtime_seconds": runtime,
        "packer_calls": packer_calls,
        "packer_seconds": packer_seconds,
        "cache_hits": decoder.cache_hits,
    }
