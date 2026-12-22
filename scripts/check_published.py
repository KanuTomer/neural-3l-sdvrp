"""Stage 5c: check every published Bortfeldt & Yi instance before using it.

For each instance: can every box go in an empty truck under the loading rules (otherwise there is no
solution); how many orders need direct trips; lower bounds on the trucks by volume and by weight,
which must not exceed the published best; and how the distance table behaves (triangle inequality,
how well 2D positions recovered by MDS reproduce it).

    .venv/Scripts/python.exe scripts/check_published.py [--names Sha01 by_01 ...]
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from routing3l.compiled_packer import fits_route  # noqa: E402
from routing3l.instances import Instance  # noqa: E402
from routing3l.published import list_published, load_published, published_results  # noqa: E402
from routing3l.solution import direct_trips  # noqa: E402


def table_checks(d: np.ndarray, xy: np.ndarray) -> tuple[int, float, float, float]:
    """Triangle-inequality breaks (share of i, j, k triples), the largest break, and the MDS error."""
    n = len(d)
    breaks, worst = 0, 0.0
    for j in range(n):
        via = d[:, j][:, None] + d[j, :][None, :]  # i -> j -> k
        gap = d - via
        breaks += int((gap > 1e-6 * (1 + d)).sum())
        worst = max(worst, float((gap / np.maximum(d, 1e-12)).max()))
    triples = n * (n - 1) * (n - 2)
    i, k = np.triu_indices(n, 1)
    e = np.hypot(*(xy[i] - xy[k]).T)
    rel = np.abs(e - d[i, k]) / np.maximum(d[i, k], 1e-12)
    return breaks, breaks / triples, worst, float(rel.mean()), float(rel.max())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="*", default=list_published())
    a = ap.parse_args()
    best = published_results()
    print("| Instance | Customers | Boxes | Boxes fit alone | Orders needing direct trips | Direct trips (theirs) "
          "| Trucks by volume | by weight | Published best | Triangle breaks | MDS error mean / max | Read s | Check s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    problems = []
    for name in a.names:
        t = time.perf_counter()
        data = load_published(name)
        read = time.perf_counter() - t
        t = time.perf_counter()
        inst = Instance(data)
        c, rules = inst.container, inst.rules
        kinds = {(b["length"], b["width"], b["height"], b["fragile"], b["weight"]): b for b in data["boxes"]}
        alone = sum(fits_route(c, [[b]], rules) for b in kinds.values())
        trips, _ = direct_trips(inst)
        needing = len({s[0] for trip in trips for s in trip})
        volume = sum(b["length"] * b["width"] * b["height"] for b in data["boxes"])
        by_volume = math.ceil(volume / (c["L"] * c["W"] * c["H"]))
        by_weight = math.ceil(sum(b["weight"] for b in data["boxes"]) / c["max_weight"])
        check = time.perf_counter() - t
        d = np.array(data["distances"])
        xy = np.array([[cu["x"], cu["y"]] for cu in data["customers"]])
        _, share, worst, mean_err, max_err = table_checks(d, xy)
        b = best[name]
        ok = alone == len(kinds) and max(by_volume, by_weight) <= b["trucks"]
        if not ok:
            problems.append(name)
        print(f"| {name} | {data['num_customers']} | {len(data['boxes'])} | {alone}/{len(kinds)} kinds | {needing} "
              f"| {len(trips)} ({b['shuttles']}) | {by_volume} | {by_weight} | {b['trucks']} / {b['distance']:,.1f} "
              f"| {share:.2%} (worst {worst:.0%}) | {mean_err:.1%} / {max_err:.0%} | {read:.2f} | {check:.2f} |")
    print("\nAll boxes fit alone and the bounds are at or below the published best." if not problems
          else f"\nPROBLEMS: {problems}")


if __name__ == "__main__":
    main()
