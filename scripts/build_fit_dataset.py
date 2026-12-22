"""Stage 1, step 2: build the fit / no-fit dataset for the fit predictor.

Each example is one question the GA's decoder asks: "do these customers' boxes,
in this order, fit in one truck?", answered by the same packer (pack_best_of_4).

How examples are made, per instance:
  * shuffle the customers into a random order (several orders per instance);
  * fill trucks exactly like the decoder: grow the route one customer at a time and
    record every answer until the first "doesn't fit";
  * also record up to EXTRA_AFTER_FAIL longer prefixes after that failure, so the
    model sees more negatives and the rare "fits again" cases;
  * the next truck starts with the customer that failed, as in the decoder.

Instances come from training seeds only (0-999, far below the test sets' 1,000,000+):
    train 0-799, val 800-899, test 900-999 (split by instance, so no instance is shared).

Output: data/fit_<split>.npz with
    dims   int16  [N, MAX_BOXES, 3]  box length, width, height in mm, in route order, zero-padded
    nbox   int16  [N]                number of boxes
    ncust  int16  [N]                number of customers in the route
    label  bool   [N]                packer answer: fits in one truck
    offset int16  [N]                prefix length minus first-failure length (<0 before, 0 = first failure)
    seed   int32  [N]                instance seed

With --rules (stage 5d) the problems get weights, fragile boxes and the loading rules
(instances.make_realistic), orders too big for one truck first go out as direct trips, and every
answer comes from the rules packer, stop by stop in visiting order (compiled_packer.fits_route).
Loads over MAX_BOXES boxes are not asked; a truck that would pass that many counts as full.
Output then goes to data/fit_<split>_rules_<orders>.npz.

Example:
    python scripts/build_fit_dataset.py --workers 10
    python scripts/build_fit_dataset.py --rules --orders large --customers 20 --workers 10
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing3l.compiled_packer import fits_route  # noqa: E402
from routing3l.instances import Instance, generate_instance, make_realistic  # noqa: E402
from routing3l.packer import pack_best_of_4  # noqa: E402
from routing3l.solution import direct_trips, route_boxes, route_stops  # noqa: E402

MAX_BOXES = 96
EXTRA_AFTER_FAIL = 8
SPLITS = {"train": range(0, 800), "val": range(800, 900), "test": range(900, 1000)}


def examples_for_instance(seed: int, customers: int, orders: int, kind: str = "normal", rules: bool = False) -> list[tuple]:
    data = generate_instance(customers, seed, orders=kind)
    if rules:  # stage 5d: what is left after direct trips, so every customer fits an empty truck alone
        data = direct_trips(Instance(make_realistic(data)))[1]
    inst = Instance(data)
    rng = random.Random(seed)
    out = []

    def ask(route: list[int]) -> bool:
        boxes = route_boxes(inst, route)
        if rules and len(boxes) > MAX_BOXES:
            # Not asked: the dataset drops such rows anyway, and the rules packer is slow on long loads.
            # A truck that reaches this many boxes counts as full (only with --rules, so the old data is unchanged).
            return False
        if rules:
            fits = fits_route(inst.container, route_stops(inst, route), inst.rules)
        else:
            fits = pack_best_of_4(inst.container, boxes)["feasible"]
        dims = [(round(b["length"]), round(b["width"]), round(b["height"])) for b in boxes]
        out.append([dims, len(route), fits, None, seed])
        return fits

    for _ in range(orders):
        order = rng.sample(inst.customer_ids, len(inst.customer_ids))
        start = 0
        while start < len(order):
            first = len(out)
            end = start + 1  # a single customer always fits (generator guarantees it)
            while end < len(order) and ask(order[start:end + 1]):
                end += 1
            if end >= len(order):  # last truck: ran out of customers before any failure
                for row in out[first:]:
                    row[3] = -99  # "no failure seen"
                break
            fail_len = end + 1 - start
            for k in range(fail_len + 1, min(fail_len + EXTRA_AFTER_FAIL, len(order) - start) + 1):
                ask(order[start:start + k])
            for row in out[first:]:
                row[3] = row[1] - fail_len
            start = end
    return [tuple(r) for r in out]


def to_arrays(rows: list[tuple]) -> dict[str, np.ndarray]:
    rows = [r for r in rows if len(r[0]) <= MAX_BOXES]
    n = len(rows)
    dims = np.zeros((n, MAX_BOXES, 3), dtype=np.int16)
    for i, r in enumerate(rows):
        dims[i, : len(r[0])] = r[0]
    return {
        "dims": dims,
        "nbox": np.array([len(r[0]) for r in rows], dtype=np.int16),
        "ncust": np.array([r[1] for r in rows], dtype=np.int16),
        "label": np.array([r[2] for r in rows], dtype=bool),
        "offset": np.array([r[3] for r in rows], dtype=np.int16),
        "seed": np.array([r[4] for r in rows], dtype=np.int32),
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--customers", type=int, default=50)
    p.add_argument("--orders", type=int, default=10, help="random customer orders per instance")
    p.add_argument("--limit", type=int, help="only the first N instances of each split (for testing)")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--out-dir", type=Path, default=Path("data"))
    p.add_argument("--rules", action="store_true", help="the loading rules and the rules packer (stage 5d)")
    p.add_argument("--orders-kind", dest="kind", choices=("normal", "large", "mixed"), default="normal",
                   help="the generator's order sizes")
    a = p.parse_args()

    with ProcessPoolExecutor(a.workers) as pool:
        for split, seeds in SPLITS.items():
            seeds = list(seeds)[: a.limit]
            t = time.perf_counter()
            n = len(seeds)
            parts = pool.map(examples_for_instance, seeds, [a.customers] * n, [a.orders] * n, [a.kind] * n,
                             [a.rules] * n, chunksize=4)
            rows = [r for part in parts for r in part]
            arrays = to_arrays(rows)
            tag = f"_rules_{a.kind}" if a.rules else ""
            path = a.out_dir / f"fit_{split}{tag}{'_smoke' if a.limit else ''}.npz"
            np.savez_compressed(path, **arrays)
            lab, off, nb = arrays["label"], arrays["offset"], arrays["nbox"]
            near = np.abs(off) <= 2
            print(f"{split}: {len(lab)} examples from {len(seeds)} instances in {time.perf_counter() - t:.0f}s "
                  f"(dropped {len(rows) - len(lab)} over {MAX_BOXES} boxes) -> {path}")
            print(f"    fits {lab.mean():.1%}; boxes median {int(np.median(nb))}, max {nb.max()}; "
                  f"within 2 customers of the limit: {near.mean():.1%} of examples, {lab[near].mean():.1%} of those fit; "
                  f"fits again after a failure: {int((lab & (off > 0)).sum())}/{int((off > 0).sum())}")


if __name__ == "__main__":
    main()
