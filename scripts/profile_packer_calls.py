"""Stage 1, step 1: how much could a perfect fit predictor save?

Runs the unchanged baseline-C GA with a decoder that records every packer call
(size, answer, time). It then works out what "predict, then verify" would have
cost if the predictor were perfect: per truck, only two packer calls are needed,
"does this truck's route fit?" and "does it fail with the next customer added?".
Both are calls the greedy decoder already makes, so we can count them in the
same run without changing the GA's behaviour.

It also checks, on random customer orders, whether the packer is monotone:
once a growing route stops fitting, does adding more customers ever make it fit
again? (Predict-then-verify assumes it doesn't.)

Example:
    python scripts/profile_packer_calls.py --test-set data/test_R50.json --limit 4 --gens 1000
"""
from __future__ import annotations

import argparse
import json
import random
import statistics as st
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing3l import ga_baseline_c as ga  # noqa: E402
from routing3l import packer  # noqa: E402
from routing3l.instances import Instance, load_instances  # noqa: E402
from routing3l.solution import route_boxes  # noqa: E402


class ProfilingDecoder(ga.PackingDecoder):
    """Same answers as PackingDecoder; also records each distinct packer question."""

    def __init__(self, inst: Instance, cache_limit: int = 500_000) -> None:
        super().__init__(inst, cache_limit)
        self.calls: dict[tuple[int, ...], tuple[int, bool, float]] = {}  # key -> (boxes, fits, seconds)
        self.boundary: set[tuple[int, ...]] = set()
        self.decodes = 0

    def fits(self, route: list[int]) -> bool:
        key = tuple(route)
        if key in self.cache:
            self.cache_hits += 1
            return self.cache[key]
        boxes = route_boxes(self.inst, route)
        t = time.perf_counter()
        result = packer.pack_best_of_4(self.inst.container, boxes)["feasible"]
        self.calls[key] = (len(boxes), result, time.perf_counter() - t)
        if len(self.cache) >= self.cache_limit:
            self.cache.clear()
        self.cache[key] = result
        return result

    def decode(self, order: list[int]) -> list[list[int]]:
        self.decodes += 1
        routes = super().decode(order)
        # Questions a perfect predictor would still have to verify with the packer.
        pos = 0
        for r in routes:
            pos += len(r)
            if len(r) > 1:
                self.boundary.add(tuple(r))  # "does this truck fit?"
            if pos < len(order):
                self.boundary.add(tuple(r) + (order[pos],))  # "does it fail with the next one?"
        return routes


def monotonic_check(inst: Instance, orders: int, extra: int, seed: int) -> dict:
    """On random orders, after a truck's first failure, does any longer prefix fit again?"""
    rng = random.Random(seed)
    trucks = nonmono = 0
    for _ in range(orders):
        order = rng.sample(inst.customer_ids, len(inst.customer_ids))
        start = 0
        while start < len(order):
            end = start + 1  # one customer always fits an empty truck
            while end < len(order) and packer.pack_best_of_4(inst.container, route_boxes(inst, order[start:end + 1]))["feasible"]:
                end += 1
            if end >= len(order):
                break
            trucks += 1
            for k in range(end + 2, min(end + 1 + extra, len(order)) + 1):
                if packer.pack_best_of_4(inst.container, route_boxes(inst, order[start:k]))["feasible"]:
                    nonmono += 1
                    break
            start = end
    return {"trucks_checked": trucks, "fit_again_after_failure": nonmono}


def job(instance: dict, gens: int, seed: int, mono_orders: int) -> dict:
    original = ga.PackingDecoder
    holder: dict = {}

    def make(inst, *a, **k):
        holder["d"] = ProfilingDecoder(inst, *a, **k)
        return holder["d"]

    ga.PackingDecoder = make
    try:
        res = ga.run_ga(instance, ga.GAConfig(gens=gens, seed=seed))
    finally:
        ga.PackingDecoder = original
    d: ProfilingDecoder = holder["d"]
    calls = d.calls.values()
    secs_all = sum(c[2] for c in calls)
    secs_boundary = sum(d.calls[k][2] for k in d.boundary if k in d.calls)
    fit = [c for c in calls if c[1]]
    nofit = [c for c in calls if not c[1]]
    return {
        "instance": res["instance"],
        "gens": gens,
        "runtime": res["runtime_seconds"],
        "decodes": d.decodes,
        "trucks": res["trucks"],
        "distance": res["total_distance"],
        "packer_calls": len(d.calls),
        "cache_hits": d.cache_hits,
        "packer_seconds": secs_all,
        "fit_calls": len(fit),
        "nofit_calls": len(nofit),
        "fit_ms": 1000 * st.mean(c[2] for c in fit) if fit else 0,
        "nofit_ms": 1000 * st.mean(c[2] for c in nofit) if nofit else 0,
        "median_boxes_per_call": st.median(c[0] for c in calls),
        "perfect_calls": sum(k in d.calls for k in d.boundary),
        "perfect_packer_seconds": secs_boundary,
        "yes_only_calls": sum(k in d.calls and d.calls[k][1] for k in d.boundary),
        "yes_only_packer_seconds": sum(d.calls[k][2] for k in d.boundary if k in d.calls and d.calls[k][1]),
        **monotonic_check(Instance(instance), mono_orders, extra=5, seed=seed),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--test-set", type=Path, required=True)
    p.add_argument("--limit", type=int, default=4)
    p.add_argument("--gens", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mono-orders", type=int, default=50)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path)
    a = p.parse_args()

    instances = load_instances(a.test_set)[: a.limit]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(job, instances, [a.gens] * len(instances), [a.seed] * len(instances),
                             [a.mono_orders] * len(instances)))
    if a.out:
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))

    print(f"{a.test_set.name}, {len(rows)} instances, {a.gens} generations, seed {a.seed}")
    for r in rows:
        other = r["runtime"] - r["packer_seconds"]
        best = r["runtime"] / (other + r["perfect_packer_seconds"])
        print(f"  {r['instance']}: runtime {r['runtime']:.0f}s, packer {r['packer_seconds'] / r['runtime']:.0%}; "
              f"calls {r['packer_calls']} (fit {r['fit_calls']} @ {r['fit_ms']:.2f}ms, "
              f"no-fit {r['nofit_calls']} @ {r['nofit_ms']:.2f}ms), cache hits {r['cache_hits']}, "
              f"{r['packer_calls'] / r['decodes']:.1f} calls/decode")
        print(f"      perfect predictor: {r['perfect_calls']} calls "
              f"({r['perfect_calls'] / r['packer_calls']:.0%}), packer {r['perfect_packer_seconds']:.0f}s "
              f"-> best-case speed-up {best:.1f}x")
        yes = r["runtime"] / (other + r["yes_only_packer_seconds"])
        print(f"      trust 'no', verify 'yes' only: {r['yes_only_calls']} calls, packer "
              f"{r['yes_only_packer_seconds']:.0f}s -> best-case speed-up {yes:.1f}x; "
              f"fits again after a failure: {r['fit_again_after_failure']}/{r['trucks_checked']} trucks")


if __name__ == "__main__":
    main()
