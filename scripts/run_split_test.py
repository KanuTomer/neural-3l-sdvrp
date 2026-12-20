"""Stage 3, step 4: the final comparison, every method with and without split delivery.

Three test sets of 100 problems:
  L20   20 customers, large orders (the main test; no method has seen it)
  R20   20 customers, normal orders     R50   50 customers, normal orders

Five methods: nearest, savings, baseline_c, proposed and network. Every method searches with the same
compiled packer and gets the same clean-up, so each has up to six versions:
  whole, whole+2opt, whole+2opt+move    searched with whole orders, also cleaned up with whole orders
  whole+2opt+split                      searched with whole orders; the clean-up may split them
  split, split+2opt+split               searched with splitting (both GAs, and the network on L20)
"move" moves a whole order to another truck; "split" may also divide it over 2 or 3 trucks.

Fixed before any result of the L20 test set was seen:
  networks     L20: route_L20_whole_1h.pt and route_L20_split_1h.pt. R20, R50: the stage 2 networks; no
               network was trained to split normal orders, so there only the clean-up splits.
  GAs          1000 generations, population 80, seed 42
  questions    All on L20. Distance is the main score, trucks beside it; a method "with splitting" is
               its last version above (split+2opt+split if it has that, or else whole+2opt+split).
               1. Network against each GA, all with splitting.   2. Network against savings, same.
               3. What splitting adds to each method: "with splitting" against whole+2opt+move.

All routes are recomputed by evaluate_solution with the original packer. Times: the classical methods,
the network and the first 10 problems of each set for the GAs run one at a time on one processor core
(the network also uses the GPU). The other GA runs go --workers at a time and their times are not used.
Every finished run is saved at once, so running the same command again continues where it stopped.

Example:
    python scripts/run_split_test.py --trial          # 3 development problems per set, 10 generations
    python scripts/run_split_test.py                  # the test sets, once
    python scripts/run_split_test.py --report-only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numba
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing3l.compiled_check import CompiledCheck, SplitCompiledCheck  # noqa: E402
from routing3l.ga_baseline_c import GAConfig, run_ga  # noqa: E402
from routing3l.ga_proposed import run_proposed  # noqa: E402
from routing3l.heuristics import METHODS, two_opt  # noqa: E402
from routing3l.instances import Instance, generate_instance, load_instances  # noqa: E402
from routing3l.route_model import RouteNet, build_routes  # noqa: E402
from routing3l.simulator import InstanceBatch, MLPCheck  # noqa: E402
from routing3l.solution import evaluate_solution  # noqa: E402
from routing3l.split import MAX_PARTS, SplitDecoder, WholeDecoder, split_move  # noqa: E402

SETS = {"L20": (20, "large"), "R20": (20, "normal"), "R50": (50, "normal")}
NETWORKS = {"L20": {"whole": "route_L20_whole_1h", "split": "route_L20_split_1h"},
            "R20": {"whole": "route_R20"}, "R50": {"whole": "route_R50"}}
GAS = {"baseline_c": run_ga, "proposed": run_proposed}
CLASSICAL = ("nearest", "savings")
ORDER = (*CLASSICAL, *GAS, "network")
VERSIONS = {"whole": ("", "+2opt", "+2opt+move", "+2opt+split"), "split": ("", "+2opt+split")}
TRIAL_SEED, TIMED = 2_400_000, 10
OUT, STAGE2 = Path("results/test_split.jsonl"), Path("results/test_final.jsonl")
NUMBERS = ("total_distance", "trucks", "mean_fill", "split_customers", "extra_stops", "infeasible_routes")


def clean_up(inst: Instance, routes: list[list], how: str) -> list[list]:
    if "+2opt" in how:
        routes = two_opt(inst, routes)
    for move, parts in (("+move", 1), ("+split", MAX_PARTS)):
        if how.endswith(move):
            routes = two_opt(inst, split_move(SplitDecoder(inst), routes, parts))
    return routes


def versions(set_name: str, data: dict, method: str, mode: str, routes: list[list], seconds: float, alone: bool) -> list[dict]:
    """One row per version of a solution; `seconds` is the time the method itself took."""
    rows, inst = [], Instance(data)
    for how in VERSIONS[mode]:
        start = time.perf_counter()
        cleaned = clean_up(inst, routes, how)
        took = seconds + time.perf_counter() - start
        checked = evaluate_solution(inst, cleaned, allow_split="split" in mode + how)
        rows.append({"set": set_name, "instance": data["name"], "method": method, "version": mode + how,
                     **{k: checked[k] for k in NUMBERS}, "seconds": took if alone else None, "routes": cleaned})
    return rows


def run_ga_job(set_name: str, data: dict, method: str, mode: str, gens: int, alone: bool) -> list[dict]:
    if alone:  # so that numba's start-up is not counted
        run_one(method, mode, data, 1)
    r = run_one(method, mode, data, gens)
    return versions(set_name, data, method, mode, r["routes"], r["runtime_seconds"], alone)


def run_one(method: str, mode: str, data: dict, gens: int) -> dict:
    config, split = GAConfig(gens=gens), mode == "split"
    if method == "baseline_c":
        return run_ga(data, config, SplitDecoder if split else WholeDecoder, allow_split=split)
    return run_proposed(data, config, SplitDecoder if split else WholeDecoder)


@torch.no_grad()
def run_network(set_name: str, mode: str, problems: list[dict]) -> list[dict]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    saved = torch.load(f"results/{NETWORKS[set_name][mode]}.pt", map_location=device, weights_only=True)
    model = RouteNet(**saved["config"]).to(device).eval()
    model.load_state_dict(saved["state_dict"])
    fit, check = MLPCheck(device=device), SplitCompiledCheck if model.split else CompiledCheck

    def solve(data: dict) -> tuple[list[list], float]:
        start = time.perf_counter()
        sim, _ = build_routes(model, InstanceBatch([data], device), check(), fit, greedy=True)
        best = int(sim.distance[0].argmin())
        return sim.routes()[0][best], time.perf_counter() - start

    solve(problems[0])  # warm-up, not counted
    return [row for data in problems for row in versions(set_name, data, "network", mode, *solve(data), True)]


def run_classical(set_name: str, method: str, problems: list[dict]) -> list[dict]:
    rows = []
    for data in problems:
        start = time.perf_counter()
        routes = METHODS[method](Instance(data))
        rows += versions(set_name, data, method, "whole", routes, time.perf_counter() - start, True)
    return rows


def paired(a: dict, b: dict, names: list[str]) -> str:
    d = np.array([a[i]["total_distance"] / b[i]["total_distance"] - 1 for i in names]) * 100
    t = np.array([a[i]["trucks"] - b[i]["trucks"] for i in names], float)
    margin = 1.96 / len(names) ** 0.5
    return (f"distance {d.mean():+6.2f}% +-{margin * d.std(ddof=1):.2f}, shorter/same/longer {(d < -1e-6).sum()}/"
            f"{(abs(d) <= 1e-6).sum()}/{(d > 1e-6).sum()}; trucks {t.mean():+.2f} +-{margin * t.std(ddof=1):.2f}")


def report(rows: list[dict]) -> None:
    for s in SETS:
        table: dict[tuple[str, str], dict[str, dict]] = {}
        for r in rows:
            if r["set"] == s:
                table.setdefault((r["method"], r["version"]), {})[r["instance"]] = r
        if not table:
            continue
        names = sorted(set.intersection(*(set(t) for t in table.values())))
        print(f"\n=== {s}: {SETS[s][0]} customers, {SETS[s][1]} orders, {len(names)} problems solved by every method")
        for (m, v), t in sorted(table.items(), key=lambda x: ORDER.index(x[0][0])):
            mean = {k: np.mean([t[i][k] for i in names]) for k in NUMBERS}
            times = [r["seconds"] for r in t.values() if r["seconds"] is not None]
            print(f"  {m:<11}{v:<18}{mean['total_distance']:>7.0f}  {mean['trucks']:5.2f} trucks  fill {mean['mean_fill']:.3f}  "
                  f"split customers {mean['split_customers']:5.2f}  median {np.median(times):7.3f} s ({len(times)} timed)  "
                  f"overloaded {sum(r['infeasible_routes'] for r in t.values())}")
        best = {m: table.get((m, "split+2opt+split"), table[m, "whole+2opt+split"]) for m in ORDER}
        whole = {m: table[m, "whole+2opt+move"] for m in ORDER}
        print("  what splitting adds (with splitting against whole+2opt+move):")
        for m in ORDER:
            print(f"    {m:<11}{paired(best[m], whole[m], names)}")
        for title, group in (("all with splitting", best), ("all with whole orders (2opt+move)", whole)):
            print(f"  network against the others, {title}:")
            for m in ORDER[:-1]:
                print(f"    {m:<11}{paired(group['network'], group[m], names)}")
            print(f"    (proposed against baseline_c: {paired(group['proposed'], group['baseline_c'], names)})")
    if STAGE2.exists():  # the same whole-order runs as in stage 2 must give the same routes
        old = {(r["method"], r["instance"]): r["routes"] for r in map(json.loads, STAGE2.read_text(encoding="utf-8").splitlines())}
        same = [json.loads(json.dumps(r["routes"])) == old[r["method"], r["instance"]] for r in rows
                if r["version"] == "whole" and (r["method"], r["instance"]) in old]
        print(f"\nsame routes as in the stage 2 test: {sum(same)} of {len(same)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trial", action="store_true", help="development problems and 10 generations, to check the script")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = OUT.with_name("trial_split.jsonl") if a.trial else OUT
    if a.trial and not a.report_only:
        out.unlink(missing_ok=True)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] if out.exists() else []
    if a.report_only:
        return report(rows)

    gens, timed = (10, 1) if a.trial else (1000, TIMED)
    problems = {s: [generate_instance(n, TRIAL_SEED + i, orders=orders) for i in range(3)] if a.trial
                else load_instances(Path(f"data/test_{s}.json")) for s, (n, orders) in SETS.items()}
    numba.set_num_threads(1)
    begin = time.perf_counter()
    with out.open("a", encoding="utf-8") as f:
        def save(new: list[dict]) -> None:
            rows.extend(new)
            f.writelines(json.dumps(r) + "\n" for r in new)
            f.flush()

        def log(text: str) -> None:
            print(f"{text}, {(time.perf_counter() - begin) / 60:.1f} min", flush=True)

        done = {(r["set"], r["method"], r["version"], r["instance"]) for r in rows}
        for s, data in problems.items():
            for m in CLASSICAL:
                if (s, m, "whole", data[-1]["name"]) not in done:
                    save(run_classical(s, m, data))
            for mode in NETWORKS[s]:
                if (s, "network", mode, data[-1]["name"]) not in done:
                    save(run_network(s, mode, data))
            log(f"{s}: classical methods and network done")

        jobs = [(s, d, m, mode, gens, i < timed) for mode in ("split", "whole") for s in reversed(SETS)
                for m in GAS for i, d in enumerate(problems[s]) if (s, m, mode, d["name"]) not in done]
        alone = [j for j in jobs if j[-1]]
        for i, job in enumerate(alone, 1):
            save(run_ga_job(*job))
            if i % 10 == 0 or i == len(alone):
                log(f"timed GA runs: {i}/{len(alone)}")
        with ProcessPoolExecutor(a.workers) as pool:
            futures = [pool.submit(run_ga_job, *j) for j in jobs if not j[-1]]
            for i, future in enumerate(as_completed(futures), 1):
                save(future.result())
                if i % 100 == 0 or i == len(futures):
                    log(f"other GA runs: {i}/{len(futures)}")
    report(rows)


if __name__ == "__main__":
    main()
