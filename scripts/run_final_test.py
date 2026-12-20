"""Stage 2, step 6: the final comparison. Every method solves the same problems with the same packer.

  classical      nearest customer and savings, each with and without 2-opt
  network        the trained route builder (best of N greedy solutions), with and without 2-opt
  baseline_c     the dissertation's baseline GA, limited by the packer
  proposed       the dissertation's proposed model, limited by the packer

All routes are recomputed by evaluate_solution. Both GAs use the same generations, population and seed.
The classical methods and the network are timed one problem at a time; the GAs run --workers at a time.

Fixed before any test result was seen: the models (results/route_R20.pt, results/route_R50.pt),
1000 generations, population 80, GA seed 42. The questions, on distance and on trucks:
  1. network+2opt against savings+2opt     2. network+2opt against proposed     3. proposed against baseline_c

Each finished GA run is saved at once, so running the same command again continues where it stopped.

Example:
    python scripts/run_final_test.py --trial          # 4 development problems per size, 10 generations
    python scripts/run_final_test.py                  # the test sets, once
    python scripts/run_final_test.py --report-only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from score_route_model import solve  # noqa: E402

from routing3l.ga_baseline_c import GAConfig, run_ga  # noqa: E402
from routing3l.ga_proposed import run_proposed  # noqa: E402
from routing3l.heuristics import METHODS, run_heuristic, two_opt  # noqa: E402
from routing3l.instances import Instance, generate_instance, load_instances  # noqa: E402
from routing3l.route_model import RouteNet  # noqa: E402
from routing3l.simulator import MLPCheck  # noqa: E402
from routing3l.solution import evaluate_solution  # noqa: E402

SIZES = (20, 50)
TRIAL_SEED = 2_200_000
SAVED = {50: Path("results/test_R50_baseline_c_1000gen.jsonl")}  # baseline C already ran with these settings
GAS = {"baseline_c": run_ga, "proposed": run_proposed}
KEEP = ("method", "customers", "instance", "total_distance", "trucks", "mean_fill", "infeasible_routes",
        "runtime_seconds", "routes")
PAIRS = [("network+2opt", "savings+2opt"), ("network+2opt", "proposed"), ("proposed", "baseline_c"),
         ("proposed", "savings+2opt"), ("network+2opt", "baseline_c"), ("network", "savings+2opt")]


def run_method(method: str, customers: int, data: dict, config: GAConfig) -> dict:
    r = GAS[method](data, config) if method in GAS else run_heuristic(data, method)
    return {k: v for k, v in (r | {"method": method, "customers": customers}).items() if k in KEEP}


@torch.no_grad()
def run_network(customers: int, problems: list[dict]) -> list[dict]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    saved = torch.load(f"results/route_R{customers}.pt", map_location=device, weights_only=True)
    model = RouteNet(**saved["config"]).to(device).eval()
    model.load_state_dict(saved["state_dict"])
    fit = MLPCheck(device=device)
    solve(model, problems[:1], fit, device)  # warm-up, not counted
    rows = []
    for data in problems:
        start = time.perf_counter()
        routes = solve(model, [data], fit, device)[0]
        seconds = time.perf_counter() - start
        inst = Instance(data)
        improved = two_opt(inst, routes)
        for method, r, t in (("network", routes, seconds), ("network+2opt", improved, time.perf_counter() - start)):
            checked = evaluate_solution(inst, r)
            rows.append({"method": method, "customers": customers, "instance": data["name"], "runtime_seconds": t, "routes": r}
                        | {k: checked[k] for k in ("total_distance", "trucks", "mean_fill", "infeasible_routes")})
    return rows


def report(rows: list[dict]) -> None:
    for n in SIZES:
        table: dict[str, dict[str, dict]] = {}
        for r in rows:
            if r["customers"] == n:
                table.setdefault(r["method"], {})[r["instance"]] = r
        names = sorted(set.intersection(*(set(t) for t in table.values())))
        print(f"\n{n} customers, {len(names)} problems solved by every method")
        col = {m: {k: np.array([t[i][k] for i in names], float) for k in KEEP[3:8]} for m, t in table.items()}
        for m, c in col.items():
            print(f"  {m:<13} distance {c['total_distance'].mean():7.0f}  trucks {c['trucks'].mean():.2f}  fill {c['mean_fill'].mean():.3f}  "
                  f"median time {np.median(c['runtime_seconds']):8.2f} s  overloaded trucks {c['infeasible_routes'].sum():.0f}")
        for a, b in PAIRS:
            if a not in col or b not in col:
                continue
            d = (col[a]["total_distance"] / col[b]["total_distance"] - 1) * 100
            t = col[a]["trucks"] - col[b]["trucks"]
            margin = 1.96 / len(names) ** 0.5
            print(f"  {a} vs {b}: distance {d.mean():+.2f}% +-{margin * d.std(ddof=1):.2f}, shorter/same/longer "
                  f"{(d < -1e-6).sum()}/{(abs(d) <= 1e-6).sum()}/{(d > 1e-6).sum()}; trucks {t.mean():+.2f} "
                  f"+-{margin * t.std(ddof=1):.2f}, more/fewer {(t > 0).sum()}/{(t < 0).sum()}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trial", action="store_true", help="development problems and 10 generations, to check the script")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    out = Path("results") / ("trial_final.jsonl" if a.trial else "test_final.jsonl")
    if a.trial and not a.report_only:
        out.unlink(missing_ok=True)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] if out.exists() else []
    if a.report_only:
        return report(rows)

    config = GAConfig(gens=10 if a.trial else 1000, seed=42)
    problems = {n: [generate_instance(n, TRIAL_SEED + i) for i in range(4)] if a.trial
                else load_instances(Path(f"data/test_R{n}.json")) for n in SIZES}
    start = time.perf_counter()
    with out.open("a", encoding="utf-8") as f:
        def save(new: list[dict]) -> None:
            rows.extend(new)
            f.writelines(json.dumps(r) + "\n" for r in new)
            f.flush()

        done = {(r["method"], r["instance"]) for r in rows}
        for n, data in problems.items():  # timed one at a time, before the GAs load the processor
            if ("network+2opt", data[-1]["name"]) not in done:
                save([run_method(m, n, d, config) for m in METHODS for d in data] + run_network(n, data))
            if n in SAVED and not a.trial and ("baseline_c", data[0]["name"]) not in done:
                runs = [json.loads(line) for line in SAVED[n].read_text(encoding="utf-8").splitlines()]
                runs = [r for r in runs if r["config"]["seed"] == config.seed]
                assert all(r["config"]["gens"] == config.gens and r["config"]["pop_size"] == config.pop_size for r in runs)
                save([{k: v for k, v in (r | {"method": "baseline_c", "customers": n}).items() if k in KEEP} for r in runs])
        print(f"classical methods and network done in {time.perf_counter() - start:.0f}s", flush=True)

        done = {(r["method"], r["instance"]) for r in rows}
        jobs = [(m, n, d) for n in reversed(SIZES) for d in problems[n] for m in GAS if (m, d["name"]) not in done]
        with ProcessPoolExecutor(a.workers) as pool:
            futures = [pool.submit(run_method, m, n, d, config) for m, n, d in jobs]
            for i, future in enumerate(as_completed(futures), 1):
                save([future.result()])
                if i % 10 == 0 or i == len(jobs):
                    print(f"GA runs: {i}/{len(jobs)}, {(time.perf_counter() - start) / 60:.1f} min", flush=True)
    report(rows)


if __name__ == "__main__":
    main()
