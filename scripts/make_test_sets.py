"""Create the fixed test sets. Test seeds start at 1,000,000; training will only use seeds
below that, so the network never sees a test instance during training."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing3l.instances import generate_instance, save_instances  # noqa: E402

TEST_SEED_START = 1_000_000


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", type=int, nargs="+", default=[20, 50])
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()

    for size in args.sizes:
        instances = [generate_instance(size, TEST_SEED_START + i) for i in range(args.count)]
        path = args.out_dir / f"test_R{size}.json"
        save_instances(instances, path)
        resampled = sum(inst["resampled_customers"] for inst in instances)
        print(f"{path}: {len(instances)} instances of {size} customers "
              f"({resampled} customers had to redraw boxes to fit an empty truck)")


if __name__ == "__main__":
    main()
