"""Run the classical routing methods (routing3l/heuristics.py) and compare them with saved GA runs.

Takes under a minute for 100 instances. "vs GA" compares the same instances, with one GA seed.

Example:
    python scripts/run_heuristics.py --test-set data/test_R50.json --ga-runs results/test_R50_baseline_c_1000gen.jsonl
    python scripts/run_heuristics.py --test-set data/test_R20.json --ga-runs results/test_R20_baseline_c.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing3l.heuristics import METHODS, run_heuristic  # noqa: E402
from routing3l.instances import load_instances  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-set", type=Path, required=True)
    ap.add_argument("--ga-runs", type=Path, required=True)
    ap.add_argument("--ga-seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, help="default: results/<set>_heuristics.jsonl")
    a = ap.parse_args()

    instances = load_instances(a.test_set)
    names = [d["name"] for d in instances]
    ga_all = [json.loads(line) for line in a.ga_runs.read_text(encoding="utf-8").splitlines()]
    ga = {r["instance"]: r for r in ga_all if r["config"]["seed"] == a.ga_seed}
    ga_dist = np.array([ga[n]["total_distance"] for n in names])
    best = np.array([min(r["total_distance"] for r in ga_all if r["instance"] == n) for n in names])
    seeds = len({r["config"]["seed"] for r in ga_all})

    print(f"{a.test_set.stem}: {len(names)} instances; GA with {ga[names[0]]['config']['gens']} generations, seed {a.ga_seed}")
    print(f"{'method':<14}{'distance':>9}{'vs GA':>8}{'+- s.e.':>8}{'shorter':>9}{f'vs best of {seeds}':>14}"
          f"{'trucks':>8}{'fill':>7}{'infeas.':>8}{'median s':>10}")
    print(f"{'GA':<14}{ga_dist.mean():>9.0f}{'':>39}{np.mean([ga[n]['trucks'] for n in names]):>8.2f}"
          f"{np.mean([ga[n]['mean_fill'] for n in names]):>7.1%}{sum(ga[n]['infeasible_routes'] for n in names):>8}"
          f"{np.median([ga[n]['runtime_seconds'] for n in names]):>10.2f}")

    out = a.out or Path("results") / f"{a.test_set.stem}_heuristics.jsonl"
    with ProcessPoolExecutor(a.workers) as pool, out.open("w", encoding="utf-8") as f:
        for method in METHODS:
            rows = list(pool.map(run_heuristic, instances, repeat(method)))
            f.writelines(json.dumps(r) + "\n" for r in rows)
            dist = np.array([r["total_distance"] for r in rows])
            gap = dist / ga_dist - 1
            print(f"{method:<14}{dist.mean():>9.0f}{gap.mean():>+8.1%}{gap.std(ddof=1) / len(gap) ** .5:>8.1%}"
                  f"{int((gap < 0).sum()):>5}/{len(gap):<3}{(dist / best - 1).mean():>+14.1%}"
                  f"{np.mean([r['trucks'] for r in rows]):>8.2f}{np.mean([r['mean_fill'] for r in rows]):>7.1%}"
                  f"{sum(r['infeasible_routes'] for r in rows):>8}{np.median([r['runtime_seconds'] for r in rows]):>10.3f}")
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
