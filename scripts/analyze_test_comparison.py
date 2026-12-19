"""Stage 1, step 6: the statistics in reports/stage1.md, from the saved test-set runs (no GA is run).

Every comparison is paired: both settings solved the same instance with the same GA seed.
CI = 95% bootstrap interval of the mean over instances; sign p = two-sided sign test.

Example:
    python scripts/analyze_test_comparison.py
"""
from __future__ import annotations

import argparse
import json
from math import comb
from pathlib import Path

import numpy as np

PACKER, RULE, NET = "packer", "logistic:0.5", "fitnet:0.5"


def load(path: Path) -> dict[str, dict[str, dict]]:
    by: dict[str, dict[str, dict]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        by.setdefault(r["method"], {})[r["instance"]] = r
    return by


def ci(x: np.ndarray) -> str:
    rng = np.random.default_rng(0)
    means = x[rng.integers(0, len(x), (20_000, len(x)))].mean(1)
    return "[{:+.2f}, {:+.2f}]".format(*np.percentile(means, [2.5, 97.5]))


def sign_p(a: int, b: int) -> float:
    n = a + b
    return min(1.0, 2 * sum(comb(n, j) for j in range(min(a, b) + 1)) / 2 ** n) if n else 1.0


def score_at(run: dict, seconds: float) -> float:
    """Best score this run had found after `seconds` (its final score once it has finished)."""
    g = np.searchsorted(run["history_seconds"], seconds, side="right")
    return run["history"][max(g, 1) - 1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, default=Path("results/test_R50_predictors_in_ga.jsonl"))
    ap.add_argument("--baseline", type=Path, default=Path("results/test_R50_baseline_c_1000gen.jsonl"))
    a = ap.parse_args()

    by = load(a.runs)
    ids = sorted(by[PACKER])
    assert all(sorted(runs) == ids for runs in by.values()), "every setting must cover the same instances"
    col = lambda m, k: np.array([by[m][i][k] for i in ids], dtype=float)  # noqa: E731

    earlier = {r["instance"]: r for r in map(json.loads, a.baseline.read_text(encoding="utf-8").splitlines())
               if r["config"]["seed"] == by[PACKER][ids[0]]["config"]["seed"]}
    same = sum(np.allclose(earlier[i]["history"], by[PACKER][i]["history"]) for i in ids)
    print(f"cross-check: packer-only repeats the earlier baseline run on {same}/{len(ids)} instances\n")

    for m in (PACKER, RULE, NET):
        print(f"{m:<13} median time {np.median(col(m, 'runtime_seconds')):.1f}s, packer calls {np.median(col(m, 'packer_calls')):.0f}, "
              f"packer {np.median(col(m, 'packer_seconds')):.1f}s, predictor {np.median(col(m, 'predict_seconds')):.1f}s | mean distance "
              f"{col(m, 'total_distance').mean():.0f}, trucks {col(m, 'trucks').mean():.2f}, fill {col(m, 'mean_fill').mean():.1%}, "
              f"infeasible {col(m, 'infeasible_routes').sum():.0f}")

    for m, base in ((RULE, PACKER), (NET, PACKER), (NET, RULE)):
        d = (col(m, "total_distance") / col(base, "total_distance") - 1) * 100
        s = col(base, "runtime_seconds") / col(m, "runtime_seconds")
        t = col(m, "trucks") - col(base, "trucks")
        short, long, fewer, more = (int(x.sum()) for x in (d < 0, d > 0, t < 0, t > 0))
        print(f"\n{m} vs {base}\n"
              f"  distance  mean {d.mean():+.2f}% (s.e. {d.std(ddof=1) / len(d) ** .5:.2f}), CI {ci(d)}, median {np.median(d):+.2f}%; "
              f"shorter {short}, longer {long}, sign p {sign_p(short, long):.2g}\n"
              f"  speed     median {np.median(s):.2f}x, middle 80% {np.percentile(s, 10):.2f}-{np.percentile(s, 90):.2f}x, "
              f"range {s.min():.2f}-{s.max():.2f}x; slower on {int((s < 1).sum())}; geometric mean {np.exp(np.log(s).mean()):.2f}x\n"
              f"  trucks    mean {t.mean():+.2f}, CI {ci(t)}; fewer {fewer}, more {more}, sign p {sign_p(fewer, more):.2g}")

    print("\nbest distance so far at the same clock time, mean % vs packer-only (s.e.) [instances shorter]")
    for sec in (15, 30, 60, 90, 120, 180, 240):
        p = np.array([score_at(by[PACKER][i], sec) for i in ids])
        cells = []
        for m in (RULE, NET):
            x = (np.array([score_at(by[m][i], sec) for i in ids]) / p - 1) * 100
            cells.append(f"{m} {x.mean():+.1f} ({x.std(ddof=1) / len(x) ** .5:.1f}) [{int((x < 0).sum())}]")
        done = "/".join(str(int((col(m, "runtime_seconds") <= sec).sum())) for m in (PACKER, RULE, NET))
        print(f"  {sec:>3}s  " + "   ".join(cells) + f"   finished (packer/rule/net): {done}")


if __name__ == "__main__":
    main()
