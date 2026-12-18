"""Summarize baseline C results for one or more test sets.

Example:
    python scripts/summarize_baseline.py data/test_R20.json results/test_R20_baseline_c.jsonl
"""

from __future__ import annotations

import json
import math
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing3l.instances import load_instances  # noqa: E402


def volume_truck_bound(inst: dict) -> int:
    """Fewest trucks possible by volume alone (a perfect packer could do no better)."""
    c = inst["container"]
    total = sum(b["length"] * b["width"] * b["height"] for b in inst["boxes"])
    return math.ceil(total / (c["L"] * c["W"] * c["H"]))


def main(test_set: Path, results_file: Path) -> None:
    instances = {i["name"]: i for i in load_instances(test_set)}
    runs = [json.loads(line) for line in results_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    by_inst = defaultdict(list)
    for r in runs:
        by_inst[r["instance"]].append(r)

    seeds = sorted({r["config"]["seed"] for r in runs})
    spread = [(max(d) - min(d)) / min(d) for d in
              ([r["total_distance"] for r in rs] for rs in by_inst.values()) if len(d) > 1]
    extra_trucks = [r["trucks"] - volume_truck_bound(instances[r["instance"]]) for r in runs]

    print(f"== {test_set.name}: {len(by_inst)} instances x {len(seeds)} seeds = {len(runs)} runs")
    print(f"  distance per run:       mean {st.mean(r['total_distance'] for r in runs):.0f}, "
          f"median {st.median(r['total_distance'] for r in runs):.0f}")
    print(f"  best-of-seeds distance: mean {st.mean(min(r['total_distance'] for r in rs) for rs in by_inst.values()):.0f}")
    if spread:
        print(f"  seed-to-seed spread on the same instance: median {st.median(spread):.1%}, max {max(spread):.1%}")
    print(f"  trucks: mean {st.mean(r['trucks'] for r in runs):.2f}; above the volume-only lower bound by "
          f"0: {sum(e == 0 for e in extra_trucks)}, 1: {sum(e == 1 for e in extra_trucks)}, "
          f"2+: {sum(e >= 2 for e in extra_trucks)} runs")
    print(f"  mean truck fill: {st.mean(r['mean_fill'] for r in runs):.1%}")
    print(f"  infeasible routes in final solutions: {sum(r['infeasible_routes'] for r in runs)}")
    print(f"  runtime per run: median {st.median(r['runtime_seconds'] for r in runs):.1f}s "
          f"[{min(r['runtime_seconds'] for r in runs):.1f}-{max(r['runtime_seconds'] for r in runs):.1f}], "
          f"packing share median {st.median(r['packer_seconds'] / r['runtime_seconds'] for r in runs):.0%}, "
          f"packer calls median {st.median(r['packer_calls'] for r in runs):.0f}")
    last_gain = [(r["history"][-51] - r["history"][-1]) / r["history"][-1] for r in runs if len(r["history"]) > 50]
    print(f"  improvement in the last 50 generations: median {st.median(last_gain):.2%}, "
          f"runs still improving: {sum(g > 0 for g in last_gain)}/{len(last_gain)}")


if __name__ == "__main__":
    args = sys.argv[1:]
    if len(args) % 2:
        sys.exit("Give pairs: <test_set.json> <results.jsonl> ...")
    for i in range(0, len(args), 2):
        main(Path(args[i]), Path(args[i + 1]))
