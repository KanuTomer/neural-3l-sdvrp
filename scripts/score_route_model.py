"""Stage 2: score a trained route model against the classical methods on development problems it has never met.

The real packer checks every truck, and every final solution is recomputed by the same checker as the
other methods. Differences are paired (same problem, two methods) with a 95% margin of error.
Solving time is measured separately: one problem at a time, one CPU process (the network also uses the GPU).

Seeds: from 2,001,000 (the model was picked on 2,000,000-2,000,063; the test set is not used here).

Example:
    python scripts/score_route_model.py --model results/route_R20.pt --customers 20 --problems 500
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing3l.heuristics import METHODS, run_heuristic, two_opt  # noqa: E402
from routing3l.instances import Instance, generate_instance  # noqa: E402
from routing3l.route_model import RouteNet, build_routes  # noqa: E402
from routing3l.simulator import InstanceBatch, MLPCheck, PackerCheck  # noqa: E402
from routing3l.solution import evaluate_solution  # noqa: E402

SEED = 2_001_000


def finish(data: dict, routes: list[list[int]], improve: bool) -> dict:
    """Optionally clean up with 2-opt, then recompute everything with the shared checker."""
    inst = Instance(data)
    return evaluate_solution(inst, two_opt(inst, routes) if improve else routes)


@torch.no_grad()
def solve(model: RouteNet, data: list[dict], fit: MLPCheck, device: str, pool=None) -> list[list[list[int]]]:
    """The shortest of the N greedy solutions for each problem."""
    sim, _ = build_routes(model, InstanceBatch(data, device), PackerCheck(pool), fit, greedy=True)
    best = sim.distance.argmin(1).tolist()
    return [row[k] for row, k in zip(sim.routes(), best)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--customers", type=int, default=20)
    ap.add_argument("--problems", type=int, default=500)
    ap.add_argument("--timed", type=int, default=20, help="problems used to measure solving time")
    ap.add_argument("--batch", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    saved = torch.load(a.model, map_location=device, weights_only=True)
    model = RouteNet(**saved["config"]).to(device).eval()
    model.load_state_dict(saved["state_dict"])
    fit = MLPCheck(device=device)
    n = a.problems
    data = [generate_instance(a.customers, SEED + i) for i in range(n)]

    rows: dict[str, list[dict]] = {}
    with ProcessPoolExecutor(a.workers) as pool:
        for m in METHODS:
            rows[m] = list(pool.map(run_heuristic, data, [m] * n, chunksize=4))
        routes = [r for i in range(0, n, a.batch) for r in solve(model, data[i:i + a.batch], fit, device, pool)]
        rows["network"] = list(pool.map(finish, data, routes, [False] * n, chunksize=4))
        rows["network+2opt"] = list(pool.map(finish, data, routes, [True] * n, chunksize=4))

    seconds = {m: [run_heuristic(d, m)["runtime_seconds"] for d in data[:a.timed]] for m in METHODS}
    for m in ("network", "network+2opt"):
        seconds[m] = []
        for d in data[:a.timed]:
            t = time.perf_counter()
            r = solve(model, [d], fit, device)[0]
            if m.endswith("2opt"):
                two_opt(Instance(d), r)
            seconds[m].append(time.perf_counter() - t)

    print(f"{a.model} (step {saved['step']}), {n} problems with {a.customers} customers")
    ref = np.array([r["total_distance"] for r in rows["savings+2opt"]])
    ref_trucks = np.array([r["trucks"] for r in rows["savings+2opt"]])
    for m, rs in rows.items():
        d = np.array([r["total_distance"] for r in rs])
        t = np.array([r["trucks"] for r in rs])
        diff = (d / ref - 1) * 100
        print(f"  {m:<13} {d.mean():7.0f}  {t.mean():.3f} trucks  fill {np.mean([r['mean_fill'] for r in rs]):.3f}  "
              f"bad {sum(r['infeasible_routes'] for r in rs)}  {np.median(seconds[m]):6.3f} s | vs savings+2opt "
              f"{diff.mean():+6.2f}% +-{1.96 * diff.std(ddof=1) / n ** 0.5:.2f}, shorter/same/longer "
              f"{(diff < -1e-6).sum()}/{(abs(diff) <= 1e-6).sum()}/{(diff > 1e-6).sum()}, "
              f"trucks more/fewer {(t > ref_trucks).sum()}/{(t < ref_trucks).sum()}")
    if a.out:
        a.out.write_text(json.dumps({m: [{k: r[k] for k in ("total_distance", "trucks", "mean_fill", "infeasible_routes")}
                                         for r in rs] for m, rs in rows.items()} | {"seconds": seconds}), encoding="utf-8")


if __name__ == "__main__":
    main()
