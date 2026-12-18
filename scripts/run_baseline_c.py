"""Run baseline C on a test set, with one GA run per worker process.

Example (first 8 instances, 1 seed, 8 workers):
    python scripts/run_baseline_c.py --test-set data/test_R20.json --limit 8 --workers 8
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing3l.ga_baseline_c import GAConfig, run_ga  # noqa: E402
from routing3l.instances import load_instances  # noqa: E402


def _job(instance: dict, config: GAConfig) -> dict:
    return run_ga(instance, config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-set", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Only the first N instances")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--pop-size", type=int, default=GAConfig.pop_size)
    parser.add_argument("--gens", type=int, default=GAConfig.gens)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument("--out", type=Path, help="JSON-lines output (default: results/<set>_baseline_c.jsonl)")
    args = parser.parse_args()

    instances = load_instances(args.test_set)[: args.limit]
    out = args.out or Path("results") / f"{args.test_set.stem}_baseline_c.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    jobs = [(inst, GAConfig(pop_size=args.pop_size, gens=args.gens, seed=s)) for inst in instances for s in args.seeds]
    print(f"{len(jobs)} GA runs on {args.workers} worker processes -> {out}")

    start = time.perf_counter()
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool, out.open("w", encoding="utf-8") as f:
        futures = [pool.submit(_job, inst, cfg) for inst, cfg in jobs]
        for done, future in enumerate(as_completed(futures), 1):
            r = future.result()  # re-raises any worker error: a failed run is never skipped silently
            results.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"  [{done}/{len(jobs)}] {r['instance']} seed {r['config']['seed']}: "
                  f"distance {r['total_distance']:.0f}, {r['trucks']} trucks, "
                  f"{r['runtime_seconds']:.1f}s ({r['packer_seconds'] / r['runtime_seconds']:.0%} packing)")
    wall = time.perf_counter() - start

    infeasible = sum(r["infeasible_routes"] for r in results)
    print(f"\nWall clock {wall:.1f}s for {len(results)} runs "
          f"(sum of run times {sum(r['runtime_seconds'] for r in results):.1f}s)")
    print(f"Median per run: {statistics.median(r['runtime_seconds'] for r in results):.1f}s, "
          f"packing share {statistics.median(r['packer_seconds'] / r['runtime_seconds'] for r in results):.0%}, "
          f"packer calls {statistics.median(r['packer_calls'] for r in results):.0f}")
    print(f"Infeasible routes in final solutions: {infeasible}")


if __name__ == "__main__":
    main()
