"""Stage 3, step 2: does splitting orders help the methods without a network? Development problems only.

Each method solves the same problems twice, with whole orders only and with splitting allowed:

  whole                splitting
  savings+2opt+move    savings+2opt+split    the same move, for whole orders only or also for parts
  nearest+2opt+move    nearest+2opt+split
  baseline_c           baseline_c+split      the same GA, with WholeDecoder or SplitDecoder
  proposed             proposed+split

Both versions of a GA use the same fast packing check, so their run times can be compared. The GAs run
--workers at a time. All routes are recomputed by evaluate_solution.

Example:
    python scripts/compare_split.py --orders large
    python scripts/compare_split.py --orders normal --customers 50 --problems 16 --skip-gas
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing3l.ga_baseline_c import GAConfig, run_ga  # noqa: E402
from routing3l.ga_proposed import run_proposed  # noqa: E402
from routing3l.heuristics import MOVE_METHODS, run_heuristic  # noqa: E402
from routing3l.instances import Instance, generate_instance  # noqa: E402
from routing3l.solution import evaluate_solution  # noqa: E402
from routing3l.split import SplitDecoder, WholeDecoder  # noqa: E402

FIRST_SEED = 2_350_000
PAIRS = [("savings+2opt+move", "savings+2opt+split"), ("nearest+2opt+move", "nearest+2opt+split"),
         ("baseline_c", "baseline_c+split"), ("proposed", "proposed+split")]


def solve(job: tuple[str, int, str, int, int]) -> dict:
    orders, customers, method, seed, gens = job
    data, split = generate_instance(customers, seed, orders=orders), method.endswith("+split")
    if method in MOVE_METHODS:
        r = run_heuristic(data, method)
    else:
        decoder, config = SplitDecoder if split else WholeDecoder, GAConfig(gens=gens)
        r = (run_ga(data, config, decoder, allow_split=split) if method.startswith("baseline_c")
             else run_proposed(data, config, decoder))
    checked = evaluate_solution(Instance(data), r["routes"], allow_split=split)
    return {"orders": orders, "customers": customers, "method": method, "instance": data["name"],
            **{k: checked[k] for k in ("total_distance", "trucks", "mean_fill", "infeasible_routes",
                                       "split_customers", "extra_stops")},
            "runtime_seconds": r["runtime_seconds"], "packer_calls": r["packer_calls"],
            "history": r.get("history"), "routes": r["routes"]}


def mean_ci(x: np.ndarray) -> str:
    return f"{x.mean():+.1f} +-{1.96 * x.std(ddof=1) / len(x) ** .5:.1f}"


def report(rows: list[dict]) -> None:
    def column(method: str, key: str) -> np.ndarray:
        return np.array([r[key] for r in rows if r["method"] == method], float)

    print(f"{'method':<20}{'distance':>9}{'trucks':>8}{'fill':>7}{'split cust.':>12}{'median s':>10}"
          f"{'infeas.':>8}   splitting changes: distance %, trucks, problems shorter/longer")
    for pair in PAIRS:
        if not len(column(pair[0], "trucks")):
            continue
        for m in pair:
            line = (f"{m:<20}{column(m, 'total_distance').mean():>9.0f}{column(m, 'trucks').mean():>8.2f}"
                    f"{column(m, 'mean_fill').mean():>7.1%}{column(m, 'split_customers').mean():>12.2f}"
                    f"{np.median(column(m, 'runtime_seconds')):>10.2f}{column(m, 'infeasible_routes').sum():>8.0f}")
            if m == pair[1]:
                change = (column(m, "total_distance") / column(pair[0], "total_distance") - 1) * 100
                trucks = column(m, "trucks") - column(pair[0], "trucks")
                line += (f"   {mean_ci(change)}%, {mean_ci(trucks)}, "
                         f"{(change < -1e-6).sum()}/{(change > 1e-6).sum()}")
            print(line)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orders", choices=("normal", "large"), required=True)
    ap.add_argument("--customers", type=int, default=20)
    ap.add_argument("--problems", type=int, default=24)
    ap.add_argument("--gens", type=int, default=200)
    ap.add_argument("--skip-gas", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, help="also save every solution here (JSON lines)")
    a = ap.parse_args()

    methods = [m for pair in PAIRS for m in pair if not a.skip_gas or m in MOVE_METHODS]
    # Slow methods first, so the workers finish at about the same time.
    methods.sort(key=lambda m: (m in MOVE_METHODS, not m.endswith("+split")))
    jobs = [(a.orders, a.customers, m, FIRST_SEED + i, a.gens) for m in methods for i in range(a.problems)]
    with ProcessPoolExecutor(a.workers) as pool:
        rows = list(pool.map(solve, jobs))
    if a.out:
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    print(f"{a.problems} development problems, {a.customers} customers, {a.orders} orders, {a.gens} GA generations")
    report(rows)


if __name__ == "__main__":
    main()
