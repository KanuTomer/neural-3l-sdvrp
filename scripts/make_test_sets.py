"""Create the fixed test sets.

Test seeds start at 1,000,000 (normal orders) and 1,100,000 (large orders). Training and development
use other seeds, so the network never sees a test instance during training.

Example:
    python scripts/make_test_sets.py                                # data/test_R20.json and test_R50.json
    python scripts/make_test_sets.py --orders large --sizes 20      # data/test_L20.json
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing3l.instances import ORDERS, generate_instance, save_instances  # noqa: E402

TEST_SEED_START = {"normal": 1_000_000, "large": 1_100_000}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sizes", type=int, nargs="+", default=[20, 50])
    parser.add_argument("--orders", choices=ORDERS, default="normal")
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    for size in args.sizes:
        instances = [generate_instance(size, TEST_SEED_START[args.orders] + i, orders=args.orders) for i in range(args.count)]
        path = args.out_dir / f"test_{ORDERS[args.orders][0]}{size}.json"
        save_instances(instances, path)
        resampled = sum(inst["resampled_customers"] for inst in instances)
        print(f"{path}: {len(instances)} instances of {size} customers "
              f"({resampled} customers had to redraw boxes to fit an empty truck)")


if __name__ == "__main__":
    main()
