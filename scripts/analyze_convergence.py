"""Where does the GA stop improving?

Reads a results JSONL (each run stores its best score at every generation in
"history") and reports, for chosen checkpoint generations, how far the score
still was from the run's final score. Example:

    python scripts/analyze_convergence.py results/convergence_R50_1000gen.jsonl
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

CHECKPOINTS = [50, 100, 200, 300, 400, 500, 600, 800]


def first_within(history: list[float], final: float, tol: float) -> int:
    """First generation (1-based) whose best score is within tol of the final score."""
    for g, s in enumerate(history, start=1):
        if s <= final * (1 + tol):
            return g
    return len(history)


def main(path: Path) -> None:
    runs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    gens = len(runs[0]["history"])
    print(f"{path.name}: {len(runs)} runs x {gens} generations")

    print("\nGap to the generation-%d score (how much was still to gain):" % gens)
    print("  gen   median   max    runs already within 1%")
    for c in [c for c in CHECKPOINTS if c < gens]:
        gaps = [(r["history"][c - 1] - r["history"][-1]) / r["history"][-1] * 100 for r in runs]
        within = sum(g <= 1.0 for g in gaps)
        print(f"  {c:>4}  {st.median(gaps):5.2f}%  {max(gaps):5.2f}%   {within}/{len(runs)}")

    print("\nPer run:")
    print("  instance        final   gen<=2%  gen<=1%  last improvement  trucks  runtime")
    for r in runs:
        h, final = r["history"], r["history"][-1]
        last = max(g for g in range(1, len(h) + 1) if g == 1 or h[g - 1] < h[g - 2])
        print(f"  {r['instance']:<14} {final:7.0f}  {first_within(h, final, 0.02):>7}  "
              f"{first_within(h, final, 0.01):>7}  {last:>16}  {r['trucks']:>6}  {r['runtime_seconds']:6.0f}s")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
