"""Stage 7: does it help the GA to start from the network's plans? Five versions with the same total time.

               starts from                          then
  ga           random orderings                     the GA
  ga+savings   8 savings plans + random orderings   the GA (the control: would any good start do?)
  ga+network   8 network plans + random orderings   the GA (the hybrid)
  savings      savings plans                        clean up as many as time allows, no GA
  network      the network's plans                  the same

Plans come in rounds of one per customer. The first round is the network's most likely plans, or plain savings and
random variations of it. Later rounds are sampled from the network, or are new variations. Each round is cleaned up
best first (2-opt, moving and splitting orders, 2-opt), and the best plan of the whole run is the answer.
The GA versions spend the time in three parts:
  1. clean up their starting plans, for at most START of the time (those not reached start as they are)
  2. the GA, until GA_END of the time. It scores only the goal (plain=True): fewest trucks, then distance. After
     PATIENCE generations without a better score it starts again, with new random orderings and the next round's plans
  3. clean up the best plans of all its starts, best first, until the time is over

Making the plans counts as time. Everything runs on one processor thread, the network too. The final check of each
answer (evaluate_solution, the reference packer) isn't counted. Problems follow the five loading rules, and orders
may be split. Runs of one problem follow each other in random order, so a slow spell of the computer can't favour
one version. Windows 11 may keep background programs on the slow efficiency cores; the workers opt out of that. Each
row has "cpu", the share of a thread the run really got: well below 1 means the computer was too busy for a fair run.
Finished runs are saved at once; the same command continues where it stopped.

    python scripts/run_hybrid.py --trial                    # 3 problems per set, other problems than the real run
    python scripts/run_hybrid.py --workers 6                # long: ask first
    python scripts/run_hybrid.py --test                     # the 300 test problems, 30 s, one seed; about 2.2 hours: ask first
    python scripts/run_hybrid.py --report-only              # with --test: the test results
"""
from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")  # before numba is imported, here and in the workers

import argparse
import ctypes
import json
import random
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterator

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SETS = {"L20": (20, "large"), "R20": (20, "normal"), "R50": (50, "normal")}
ARMS = ("ga", "ga+savings", "ga+network", "savings", "network")
DEV_SEED, TRIAL_SEED = 2_700_000, 2_800_000
TEST_SEEDS = {"L20": 1_100_000, "R20": 1_000_000, "R50": 1_000_000}  # gives exactly the problems in data/test_*.json
START, GA_END, SEEDS_KEPT, PATIENCE, NOISE = 0.25, 0.75, 8, 50, 0.5  # NOISE: 0.2, 0.5 and 0.9 were tried on spare problems
OUT = ROOT / "results" / "hybrid_dev.jsonl"
PAIRS = (("ga+network", "ga+savings"), ("ga+network", "network"), ("ga+network", "ga"), ("ga+savings", "savings"),
         ("network", "savings"), ("network", "ga"))


def problem(name: str, seed: int) -> dict[str, Any]:
    from routing3l.instances import generate_instance, make_realistic
    customers, orders = SETS[name]
    return make_realistic(generate_instance(customers, seed, orders=orders))


class Search:
    """The best cleaned plan so far, and the clock."""

    def __init__(self, inst: Any, start: float, limit: float) -> None:
        from routing3l.split import SplitDecoder
        self.inst, self.start, self.limit = inst, start, limit
        self.decoder, self.seen = SplitDecoder(inst), set()
        self.best, self.best_key, self.best_at = None, (float("inf"), 0.0), 0.0

    def key(self, routes: list) -> tuple[int, float]:
        return len(routes), self.decoder.distance(routes)

    def left(self, share: float = 1.0) -> bool:
        return time.perf_counter() < self.start + share * self.limit

    def clean(self, routes: list, share: float = 1.0) -> list:
        from routing3l.heuristics import two_opt
        from routing3l.split import split_move
        self.seen.add(tuple(map(tuple, routes)))
        routes = split_move(self.decoder, two_opt(self.inst, routes), deadline=self.start + share * self.limit)
        routes = two_opt(self.inst, routes)
        if self.key(routes) < self.best_key:
            self.best, self.best_key, self.best_at = routes, self.key(routes), time.perf_counter() - self.start
        return routes

    def clean_all(self, plans: list, share: float = 1.0) -> list:
        """Best first; plans cleaned before are skipped, and the ones not reached in time are left as they are."""
        out = []
        for routes in plans:
            if tuple(map(tuple, routes)) in self.seen:
                continue
            out.append(self.clean(routes, share) if self.left(share) or self.best is None else routes)
        return out


def rounds(kind: str, data: dict[str, Any], search: Search, rng: random.Random) -> Iterator[list]:
    """Endless rounds of plans, each round best first."""
    from routing3l.heuristics import savings
    from routing3l.solve import network_plans
    first, n = True, len(search.inst.customer_ids)
    while True:
        if kind == "network":
            plans = network_plans(data, "route_L20_split_1h", "cpu", greedy=first)
        else:
            plans = []
            for k in range(n):
                if plans and not search.left():
                    break
                plans.append(savings(search.inst, 0.0 if first and not k else NOISE, rng))
            plans.sort(key=search.key)
        yield plans
        first = False


def run_arm(data: dict[str, Any], arm: str, limit: float, seed: int) -> dict[str, Any]:
    import torch
    from routing3l.ga_baseline_c import GAConfig
    from routing3l.ga_proposed import run_proposed
    from routing3l.instances import Instance
    from routing3l.solution import direct_trips, evaluate_solution, with_trips
    from routing3l.split import SplitDecoder
    torch.manual_seed(seed)
    original, rng, start = Instance(data), random.Random(seed), time.perf_counter()
    cpu = time.process_time()
    trips, data = direct_trips(original)
    search, gens, starts = Search(Instance(data), start, limit), None, None
    kind = arm.removeprefix("ga+")
    if arm.startswith("ga"):
        gens, starts, pool, source = 0, 0, [], None if kind == "ga" else rounds(kind, data, search, rng)
        while not starts or search.left(GA_END):
            seeds = []
            if source:
                different = list({tuple(map(tuple, p)): p for p in next(source)}.values())
                seeds = search.clean_all(different[:SEEDS_KEPT], min(GA_END, (time.perf_counter() - start) / limit + START))
            found = run_proposed(data, GAConfig(gens=1_000_000, seed=1000 * seed + starts), SplitDecoder,
                                 start + GA_END * limit, plain=True, seeds=seeds, keep=1000, patience=PATIENCE)
            gens, starts, pool = gens + len(found["history"]), starts + 1, pool + found["plans"]
        search.clean_all(sorted(pool, key=search.key))
    else:
        for plans in rounds(kind, data, search, rng):
            search.clean_all(plans)
            if not search.left():
                break
    seconds = time.perf_counter() - start
    cpu = (time.process_time() - cpu) / seconds
    checked = evaluate_solution(original, with_trips(trips, search.inst, search.best), allow_split=True)
    if checked["infeasible_routes"]:
        raise RuntimeError(f"{arm} returned a truck that can't be loaded ({data['name']})")
    return {"trucks": checked["trucks"], "distance": round(checked["total_distance"], 3), "seconds": round(seconds, 2),
            "best_at": round(search.best_at, 2), "cleaned": len(search.seen), "gens": gens,
            "starts": starts, "cpu": round(cpu, 2)}


def full_speed() -> None:
    """Windows only: opt this process out of power throttling, which would keep it on the efficiency cores."""
    if sys.platform != "win32":
        return
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = ctypes.c_void_p
    kernel.SetProcessInformation.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_ulong]
    state = (ctypes.c_ulong * 3)(1, 1, 0)  # version 1; we control the execution speed; throttling off
    if not kernel.SetProcessInformation(kernel.GetCurrentProcess(), 4, state, ctypes.sizeof(state)):  # 4: ProcessPowerThrottling
        raise ctypes.WinError(ctypes.get_last_error())


def _start_worker() -> None:
    """Compile and load everything first, so that it isn't counted."""
    import torch
    full_speed()
    torch.set_num_threads(1)
    data = problem("L20", TRIAL_SEED + 99_999)
    for arm in ARMS:
        run_arm(data, arm, 1.0, 0)


def _job(job: tuple) -> dict[str, Any]:
    name, index, arm, limit, seed, first_seed = job
    return {"set": name, "index": index, "arm": arm, "limit": limit, "seed": seed, "problem_seed": first_seed + index,
            **run_arm(problem(name, first_seed + index), arm, limit, seed)}


def _key(r: dict) -> tuple:
    return r["set"], r["problem_seed"], r["arm"], r["limit"], r["seed"]


def run(out: Path, first: dict[str, int], count: int, limits: list[float], seeds: list[int], workers: int) -> None:
    done = {_key(json.loads(line)) for line in out.open(encoding="utf-8")} if out.exists() else set()
    jobs, rng = [], random.Random(0)
    for index in range(count):
        for name in SETS:
            block = [(name, index, arm, limit, seed, first[name]) for arm in ARMS for limit in limits for seed in seeds
                     if (name, first[name] + index, arm, limit, seed) not in done]
            jobs += rng.sample(block, len(block))
    print(f"{len(jobs)} runs, about {sum(j[3] + 1 for j in jobs) / workers / 60:.0f} min", flush=True)
    if not jobs:
        return
    with ProcessPoolExecutor(workers, initializer=_start_worker) as pool, out.open("a", encoding="utf-8") as f:
        for n, future in enumerate(as_completed([pool.submit(_job, j) for j in jobs]), 1):
            f.write(json.dumps(future.result()) + "\n")
            f.flush()
            if n % 100 == 0:
                print(f"{n}/{len(jobs)}", flush=True)


def _ci(x: np.ndarray) -> float:
    return 1.96 * x.std(ddof=1) / len(x) ** 0.5 if len(x) > 1 else float("inf")


def report(out: Path) -> None:
    """Averages over the seeds first, then over the problems. '±' is a 95% interval over the problems."""
    rows = [json.loads(line) for line in out.open(encoding="utf-8")]
    slow = [r for r in rows if r["cpu"] < 0.9]
    print(f"{len(rows)} runs; {len(slow)} got less than 90% of a processor thread (lowest {min(r['cpu'] for r in rows):.0%})")
    table: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        table[r["set"], r["limit"], r["arm"], r["problem_seed"]].append(r)
    for name in SETS:
        for limit in sorted({r["limit"] for r in rows}):
            problems = [p for p in sorted({r["problem_seed"] for r in rows}) if all((name, limit, a, p) in table for a in ARMS)]
            if not problems:
                continue

            def column(arm: str, field: str) -> np.ndarray:
                return np.array([np.mean([r[field] or 0 for r in table[name, limit, arm, p]]) for p in problems])

            print(f"\n## {name}, {limit:g} s, {len(problems)} problems\n")
            print("| Version | Trucks | Distance | Spread between seeds (trucks) | Best found at | Plans cleaned | GA starts | Generations |")
            print("|---|---|---|---|---|---|---|---|")
            for arm in ARMS:
                spread = np.mean([np.ptp([r["trucks"] for r in table[name, limit, arm, p]]) for p in problems])
                print(f"| {arm} | {column(arm, 'trucks').mean():.2f} | {column(arm, 'distance').mean():,.0f} | {spread:.2f} | "
                      f"{column(arm, 'best_at').mean():.1f} s | {column(arm, 'cleaned').mean():.0f} | {column(arm, 'starts').mean():.0f} | {column(arm, 'gens').mean():.0f} |")
            print("\n| Compared | Trucks | Distance | Clearly better |\n|---|---|---|---|")
            for a, b in PAIRS:
                trucks = column(a, "trucks") - column(b, "trucks")
                longer = 100 * (column(a, "distance") / column(b, "distance") - 1)

                def beats(sign: int) -> bool:
                    """Fixed before the run: clearly fewer trucks, or no more trucks and clearly shorter."""
                    t, d = sign * trucks, sign * longer
                    return t.mean() + _ci(t) < 0 or (t.mean() <= 1e-9 and d.mean() + _ci(d) < 0)

                winner = a if beats(1) else b if beats(-1) else "neither"
                print(f"| {a} − {b} | {trucks.mean():+.2f} ± {_ci(trucks):.2f} | {longer.mean():+.1f} ± {_ci(longer):.1f}% | {winner} |")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", action="store_true", help="3 spare problems per set, one seed, saved apart")
    parser.add_argument("--test", action="store_true", help="the final test: the test sets, saved apart")
    parser.add_argument("--count", type=int, help="problems per set (20; test sets 100)")
    parser.add_argument("--limits", type=float, nargs="+", help="seconds (5 and 30; test sets 30)")
    parser.add_argument("--seeds", type=int, nargs="+", help="(1 2 3; test sets 1)")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.trial:
        name, first, count, limits, seeds = "hybrid_trial.jsonl", dict.fromkeys(SETS, TRIAL_SEED), 3, [5.0, 30.0], [1]
    elif args.test:
        name, first, count, limits, seeds = "hybrid_test.jsonl", TEST_SEEDS, 100, [30.0], [1]
    else:
        name, first, count, limits, seeds = OUT.name, dict.fromkeys(SETS, DEV_SEED), 20, [5.0, 30.0], [1, 2, 3]
    out = args.out or OUT.with_name(name)
    if not args.report_only:
        run(out, first, args.count or count, args.limits or limits, args.seeds or seeds, args.workers)
    report(out)


if __name__ == "__main__":
    main()
