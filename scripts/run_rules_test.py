"""Stage 5b: the three test sets with the loading rules on, against the same pipeline with them off.

Each problem is solved by routing3l/solve.py exactly as the demo does (the method, then 2-opt, moving or
splitting orders, 2-opt again), once as it is and once after make_realistic: weights, fragile boxes, a
3,500 kg limit and the rules C1-C5 (routing3l/packer.py). With the rules, orders too big for one truck go
out in full trucks first (solution.direct_trips), and the goal is fewest trucks, then distance.

The networks are the stage 2-3 ones: they were trained without the rules, and only their loading check
knows them. Every answer is checked by evaluate_solution with the reference packer and checker.

Runs go --workers at a time, so the times show only rough cost. Finished runs are saved at once; running
the same command again continues where it stopped.

    python scripts/run_rules_test.py --trial                                   # 2 problems per set
    python scripts/run_rules_test.py --methods network savings --workers 6
    python scripts/run_rules_test.py --methods proposed --gens 200 --workers 8 # long: ask first
    python scripts/run_rules_test.py --report-only

Stage 5d changed how the network's plan is picked when trucks come first. Its new answers (rules on only) go
to results/test_rules_5d.jsonl and are compared, problem by problem, with the 5b rows of every method:

    python scripts/run_rules_test.py --stage-5d --workers 7
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SETS = ("L20", "R20", "R50")
KEEP = ("trucks", "total_distance", "split_customers", "extra_stops", "mean_fill", "direct_trips", "seconds")


def _job(args: tuple) -> dict:
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    from routing3l.instances import load_instances, make_realistic
    from routing3l.solve import solve
    name, index, method, split, rules, gens = args
    data = load_instances(ROOT / "data" / f"test_{name}.json")[index]
    if rules:
        data = make_realistic(data)
    answer = solve(data, method, split, gens)
    return {"set": name, "index": index, "instance": data["name"], "method": method, "split": split,
            "rules": rules, "gens": gens if method == "proposed" else None, **{k: answer[k] for k in KEEP}}


def _key(r: dict) -> tuple:
    return r["set"], r["index"], r["method"], r["split"], r["rules"], r["gens"]


def run(out: Path, methods: list[str], gens: int, count: int, workers: int, with_rules: tuple = (False, True)) -> None:
    done = {_key(json.loads(line)) for line in out.open(encoding="utf-8")} if out.exists() else set()
    jobs = [(s, i, m, split, rules, gens if m == "proposed" else None)
            for s in SETS for i in range(count) for m in methods for split in (True, False) for rules in with_rules]
    jobs = [j for j in jobs if j not in done]
    print(f"{len(jobs)} runs to do, {len(done)} already saved")
    with ProcessPoolExecutor(workers) as pool, out.open("a", encoding="utf-8") as f:
        futures = [pool.submit(_job, j) for j in jobs]
        for n, future in enumerate(as_completed(futures), 1):
            f.write(json.dumps(future.result()) + "\n")
            f.flush()
            if n % 50 == 0 or n == len(jobs):
                print(f"{n} of {len(jobs)}", flush=True)


def report(out: Path) -> None:
    rows = [json.loads(line) for line in out.open(encoding="utf-8")]
    groups = defaultdict(list)
    for r in rows:
        groups[r["set"], r["method"], r["split"], r["rules"]].append(r)
    print(f"{'set':4} {'method':9} {'split':6} {'rules':6} {'n':>4} {'trucks':>7} {'distance':>9} {'direct':>7} "
          f"{'fill':>6} {'split':>6} {'sec':>6}")
    for (s, m, split, rules), g in sorted(groups.items()):
        print(f"{s:4} {m:9} {str(split):6} {str(rules):6} {len(g):4} {mean(r['trucks'] for r in g):7.2f} "
              f"{mean(r['total_distance'] for r in g):9.0f} {mean(r['direct_trips'] for r in g):7.2f} "
              f"{mean(r['mean_fill'] for r in g):6.1%} {mean(r['split_customers'] for r in g):6.2f} "
              f"{mean(r['seconds'] for r in g):6.2f}")
    # Network against savings with the rules on, problem by problem: trucks first, then distance.
    for s in SETS:
        for split in (True, False):
            net = {r["index"]: r for r in groups.get((s, "network", split, True), [])}
            sav = {r["index"]: r for r in groups.get((s, "savings", split, True), [])}
            both = sorted(set(net) & set(sav))
            if len(both) < 2:
                continue
            fewer = sum(net[i]["trucks"] < sav[i]["trucks"] for i in both)
            more = sum(net[i]["trucks"] > sav[i]["trucks"] for i in both)
            gap = [net[i]["total_distance"] / sav[i]["total_distance"] - 1 for i in both]
            print(f"{s} split={split}: network vs savings with rules, {len(both)} problems: fewer trucks in {fewer}, "
                  f"more in {more}; distance {mean(gap):+.1%} (sd {stdev(gap):.1%})")


def compare_5d(new: Path, old: Path) -> None:
    """The network now minus each 5b method, mean +- 95% interval over the same problems, rules on."""
    def read(path: Path) -> dict:
        rows = [json.loads(line) for line in path.open(encoding="utf-8")]
        return {(r["set"], r["split"], r["method"], r["index"]): r for r in rows if r["rules"]}

    def ci(x: list[float]) -> str:
        return f"{mean(x):+.2f} +- {1.96 * stdev(x) / len(x) ** 0.5:.2f}"

    now, before = read(new), read(old)
    for split in (True, False):
        for s in SETS:
            mine = [now[s, split, "network", i] for i in range(100)]
            print(f"{s} split={split}: network now {mean(r['trucks'] for r in mine):.2f} trucks, "
                  f"{mean(r['total_distance'] for r in mine):.0f}")
            for m in ("network", "savings", "proposed"):
                other = [before.get((s, split, m, i)) for i in range(100)]
                if None in other:
                    continue
                pairs = [((a["trucks"], a["total_distance"]), (b["trucks"], b["total_distance"])) for a, b in zip(mine, other)]
                print(f"    minus 5b {m:8} {mean(b[0] for _, b in pairs):5.2f}/{mean(b[1] for _, b in pairs):.0f}: "
                      f"trucks {ci([a[0] - b[0] for a, b in pairs])}, distance {ci([100 * (a[1] / b[1] - 1) for a, b in pairs])}%, "
                      f"better in {sum(a < b for a, b in pairs)}, worse in {sum(a > b for a, b in pairs)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--methods", nargs="+", default=["network", "savings"], choices=["network", "savings", "proposed"])
    parser.add_argument("--gens", type=int, default=200)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--trial", action="store_true", help="2 problems per set, written to a separate file")
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--stage-5d", action="store_true", help="the network's new answers, compared with the 5b rows")
    args = parser.parse_args()
    if args.stage_5d:
        out, old = ROOT / "results" / "test_rules_5d.jsonl", ROOT / "results" / "test_rules.jsonl"
        if not args.report_only:
            run(out, ["network"], args.gens, 100, args.workers, (True,))
        return compare_5d(out, old)
    out = ROOT / "results" / ("test_rules_trial.jsonl" if args.trial else "test_rules.jsonl")
    if not args.report_only:
        run(out, args.methods, args.gens, 2 if args.trial else 100, args.workers)
    report(out)


if __name__ == "__main__":
    main()
