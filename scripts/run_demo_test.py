"""The demo's own test: every method with the demo's search time on the 300 test problems.

The same call as the app and the API: solve(problem, method, split, search=5), without the loading rules, for the
shortest distance. The app shows these averages beside its answers. Each run gets one processor thread; the methods of
one problem follow each other in random order, so a slow spell of the computer can't favour one. "cpu" is the share of
a thread the run really got (see run_hybrid.py). Finished runs are saved at once; the same command continues.

    python scripts/run_demo_test.py --trial          # 2 spare problems per set, saved nowhere
    python scripts/run_demo_test.py                  # 1,800 runs, about 25 minutes: ask first
    python scripts/run_demo_test.py --report-only    # against one plan per method (stage 3, results/test_split.jsonl)
"""
from __future__ import annotations

import os

os.environ.setdefault("NUMBA_NUM_THREADS", "1")  # before numba is imported, here and in the workers

import argparse
import json
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent.parent), str(Path(__file__).resolve().parent)]

from run_hybrid import SETS, TEST_SEEDS, TRIAL_SEED, _ci, full_speed  # noqa: E402

RESULTS = Path(__file__).resolve().parent.parent / "results"
OUT, OLD = RESULTS / "test_demo.jsonl", RESULTS / "test_split.jsonl"
METHODS = ("network", "savings", "proposed")


def _start_worker() -> None:
    """Compile and load everything first, so that it isn't counted."""
    import torch
    full_speed()
    torch.set_num_threads(1)
    for name in SETS:
        for method in METHODS:
            for split in (True, False):
                _job((name, TRIAL_SEED + 99_999, method, split, 0.2))


def _job(job: tuple) -> dict[str, Any]:
    from routing3l.instances import generate_instance
    from routing3l.solve import solve
    name, seed, method, split, search = job
    data = generate_instance(SETS[name][0], seed, orders=SETS[name][1])
    start, cpu = time.perf_counter(), time.process_time()
    answer = solve(data, method, split, search=search)
    cpu = (time.process_time() - cpu) / (time.perf_counter() - start)
    return {"set": name, "problem_seed": seed, "method": method, "split": split, "search": search,
            **{k: answer[k] for k in ("total_distance", "trucks", "mean_fill", "split_customers", "gens")},
            "seconds": round(answer["seconds"], 3), "cpu": round(cpu, 2),
            "routes": [[[s["customer"], s["boxes"]] if not s["whole_order"] else s["customer"] for s in r["stops"]]
                       for r in answer["routes"]]}


def _key(r: dict) -> tuple:
    return r["set"], r["problem_seed"], r["method"], r["split"], r["search"]


def run(first: dict[str, int], count: int, search: float, workers: int, out: Path | None) -> list[dict]:
    rows = [json.loads(line) for line in out.open(encoding="utf-8")] if out and out.exists() else []
    done, jobs, rng = {_key(r) for r in rows}, [], random.Random(0)
    for index in range(count):
        for name in SETS:
            block = [j for m in METHODS for split in (True, False) if (j := (name, first[name] + index, m, split, search)) not in done]
            jobs += rng.sample(block, len(block))
    print(f"{len(jobs)} runs, about {len(jobs) * search / workers / 60:.0f} min", flush=True)
    if jobs:
        with ProcessPoolExecutor(workers, initializer=_start_worker) as pool, out.open("a", encoding="utf-8") if out else open(os.devnull, "w") as f:
            for n, future in enumerate(as_completed([pool.submit(_job, j) for j in jobs]), 1):
                rows.append(future.result())
                f.write(json.dumps(rows[-1]) + "\n")
                f.flush()
                if n % 100 == 0:
                    print(f"{n}/{len(jobs)}", flush=True)
    return rows


def old_answers() -> dict[tuple, dict]:
    """Stage 3, one plan per method, the version solve() uses without a search time; the GA at 1,000 generations."""
    found = {(r["set"], int(r["instance"].split("_s")[1]), r["method"], r["version"]): r
             for r in map(json.loads, OLD.open(encoding="utf-8"))}
    return {(s, p, m, split): (split and found.get((s, p, m, "split+2opt+split"))
                               or found[s, p, m, "whole+2opt+split" if split else "whole+2opt+move"])
            for s, p, m, _ in found if m in METHODS for split in (True, False)}


def report(rows: list[dict], old: dict[tuple, dict]) -> None:
    """'±' is a 95% interval over the problems."""
    print(f"{len(rows)} runs, {len({_key(r) for r in rows})} different; lowest share of a thread {min(r['cpu'] for r in rows):.0%}; "
          f"longest search {max(r['seconds'] for r in rows):.2f} s; {sum(r['cpu'] < 0.9 for r in rows)} runs below 90%")
    new = {(r["set"], r["problem_seed"], r["method"], r["split"]): r for r in rows}

    def column(source: dict, name: str, method: str, split: bool, field: str) -> np.ndarray:
        return np.array([source[name, p, method, split][field] for p in sorted({k[1] for k in new if k[0] == name})], float)

    def versus(a: np.ndarray, b: np.ndarray) -> str:
        change = 100 * (a / b - 1)
        return f"{change.mean():+.1f} ± {_ci(change):.1f}% ({(change < -1e-6).sum()}/{(abs(change) <= 1e-6).sum()}/{(change > 1e-6).sum()})"

    for split in (True, False):
        for name in SETS:
            print(f"\n## {name}, {'orders may be split' if split else 'whole orders'}\n")
            print("| Method | Distance | Trucks |" + (" One plan | Trucks | Change (shorter/same/longer) |" if old else ""))
            print("|---|---|---|" + ("---|---|---|" if old else ""))
            for m in METHODS:
                d = column(new, name, m, split, "total_distance")
                line = f"| {m} | {d.mean():,.0f} | {column(new, name, m, split, 'trucks').mean():.2f} |"
                if old:
                    o = column(old, name, m, split, "total_distance")
                    line += f" {o.mean():,.0f} | {column(old, name, m, split, 'trucks').mean():.2f} | {versus(d, o)} |"
                print(line)
            for a, b in (("network", "savings"), ("network", "proposed"), ("savings", "proposed")):
                print(f"{a} against {b}: {versus(*(column(new, name, m, split, 'total_distance') for m in (a, b)))}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.trial:
        report(run(dict.fromkeys(SETS, TRIAL_SEED), 2, 5.0, args.workers, None), {})
    elif args.report_only:
        report([json.loads(line) for line in OUT.open(encoding="utf-8")], old_answers())
    else:
        report(run(TEST_SEEDS, 100, 5.0, args.workers, OUT), old_answers())


if __name__ == "__main__":
    main()
