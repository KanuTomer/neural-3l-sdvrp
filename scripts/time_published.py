"""Stage 5d: how long does each method take on the published problems? A cost check, not the benchmark.

Each problem runs alone in a fresh process, with a time limit, through the same steps as routing3l/solve.py:
direct trips, the method's routes, the clean-up and the final check. A run that hits the limit is saved with
the phases it finished. Compiling is done on Sha01 first and is not counted.

    python scripts/time_published.py --names Sha01 by_02 --limit 90
    python scripts/time_published.py --names by_02 --methods network savings --device cuda
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def one(name: str, method: str, device: str) -> None:
    """Prints one JSON line per finished phase."""
    import torch
    from routing3l import solve as s
    from routing3l.published import load_published

    def steps(data: dict, say) -> None:
        original, t = s.Instance(data), time.perf_counter()

        def done(phase: str, **more) -> None:
            nonlocal t
            say({phase: round(time.perf_counter() - t, 2), **more})
            t = time.perf_counter()

        trips, rest = s.direct_trips(original)
        inst = s.Instance(rest)
        done("direct_trips_s", direct_trips=len(trips))
        routes = s._network(rest, s.choose_network(inst, True)[0], device) if method == "network" else s.savings(inst)
        done("routes_s")
        routes = s.two_opt(inst, s.split_move(s.SplitDecoder(inst), s.two_opt(inst, routes), s.MAX_PARTS))
        done("cleanup_s")
        checked = s.evaluate_solution(original, s.with_trips(trips, inst, routes), allow_split=True)
        done("check_s", trucks=checked["trucks"], distance=round(checked["total_distance"], 1),
             infeasible=checked["infeasible_routes"])

    steps(load_published("Sha01"), lambda row: None)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    data = load_published(name)
    print(json.dumps({"customers": len(data["customers"]) - 1, "boxes": len(data["boxes"])}), flush=True)
    steps(data, lambda row: print(json.dumps(row), flush=True))
    if device == "cuda":
        print(json.dumps({"gpu_gb": round(torch.cuda.max_memory_reserved() / 2**30, 2)}), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--names", nargs="+", required=True)
    parser.add_argument("--methods", nargs="+", default=["network"], choices=["network", "savings"])
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--limit", type=float, default=90, help="seconds per run, loading and compiling included")
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.one:
        return one(args.names[0], args.methods[0], args.device)
    with (ROOT / "results" / "published_time.jsonl").open("a", encoding="utf-8") as f:
        for name in args.names:
            for method in args.methods:
                row = {"instance": name, "method": method, "device": args.device, "limit": args.limit, "finished": True}
                command = [sys.executable, __file__, "--one", "--names", name, "--methods", method, "--device", args.device]
                try:
                    text = subprocess.run(command, stdout=subprocess.PIPE, timeout=args.limit, check=True, text=True).stdout
                except subprocess.TimeoutExpired as stop:
                    text = stop.stdout or ""  # bytes on Linux, text on Windows
                    row["finished"], text = False, text if isinstance(text, str) else text.decode()
                for line in text.splitlines():
                    row |= json.loads(line)
                f.write(json.dumps(row) + "\n")
                f.flush()
                print(row, flush=True)


if __name__ == "__main__":
    main()
