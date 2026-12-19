"""Stage 1, step 5: does a fit predictor make the GA faster, and what does it cost in quality?

Runs the same GA (same seeds, same packer) with the packer-only decoder and with the
predict-the-limit decoder for each model:tau setting. All settings of one instance run at about
the same time, so a slow spell on the machine hits them equally. By default it uses 10 development instances from
the validation seeds (800-809), so choosing tau here never touches the test set.

Example:
    python scripts/compare_predictors_in_ga.py --gens 1000
    python scripts/compare_predictors_in_ga.py --gens 20 --instances 2   # quick test
    python scripts/compare_predictors_in_ga.py --report-only             # summarise a finished run
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")  # one core per GA worker

import argparse  # noqa: E402
import bisect  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing3l.ga_baseline_c import GAConfig, PackingDecoder, run_ga  # noqa: E402
from routing3l.instances import Instance, generate_instance, load_instances  # noqa: E402
from routing3l.predict_decoder import make_decoder  # noqa: E402
from routing3l.solution import route_distance  # noqa: E402

DEFAULT = ["packer", "mlp:0.15", "mlp:0.3", "mlp:0.5", "fitnet:0.15", "fitnet:0.3", "fitnet:0.5"]


def job(instance: dict, config: GAConfig, setting: str) -> dict:
    model, _, tau = setting.partition(":")
    made = []

    def build(inst: Instance) -> PackingDecoder:
        made.append(make_decoder(inst, model, float(tau or 0)))
        return made[-1]

    r = run_ga(instance, config, build, method=setting)
    d = made[0]
    r["predict_seconds"] = getattr(d, "predict_seconds", 0.0)
    r["predicted_trucks"] = getattr(d, "predicted_trucks", 0)
    # Same customer order, loaded by the packer-only decoder. Not a measure of what early closing cost:
    # the GA tuned this order to its own decoder's truck breaks, so moving the breaks usually makes it worse.
    inst = Instance(instance)
    order = [c for route in r["routes"] for c in route]
    r["redecoded_distance"] = sum(route_distance(inst, x) for x in PackingDecoder(inst).decode(order))
    return r


def summarise(rows: list[dict]) -> None:
    by = {}
    for r in rows:
        by.setdefault(r["method"], {})[(r["instance"], r["config"]["seed"])] = r
    base = by["packer"]
    print(f"\n{'setting':<12}{'time s':>8}{'speed-up':>10}{'calls':>9}{'pack s':>8}{'predict s':>10}"
          f"{'distance':>10}{'vs packer':>11}{'+- s.e.':>8}{'wins':>6}{'redecoded':>10}{'equal time':>11}{'trucks':>8}{'infeas.':>8}")
    for name, runs in by.items():
        keys = sorted(set(runs) & set(base))
        col = lambda f, src=runs: np.array([src[k][f] for k in keys], dtype=float)  # noqa: E731
        gap = col("total_distance") / col("total_distance", base) - 1
        redecoded = col("redecoded_distance") / col("total_distance", base) - 1
        # Packer-only GA stopped at the moment this run finished, on the same instance.
        at = []
        for k in keys:
            b = base[k]
            g = bisect.bisect_right(b["history_seconds"], runs[k]["runtime_seconds"])
            at.append(runs[k]["best_score"] / b["history"][max(g, 1) - 1] - 1)
        print(f"{name:<12}{np.median(col('runtime_seconds')):>8.1f}"
              f"{np.median(col('runtime_seconds', base) / col('runtime_seconds')):>9.2f}x"
              f"{np.median(col('packer_calls')):>9.0f}{np.median(col('packer_seconds')):>8.1f}{np.median(col('predict_seconds')):>10.1f}"
              f"{col('total_distance').mean():>10.0f}{gap.mean():>+11.1%}{gap.std(ddof=1) / len(gap) ** .5 if len(gap) > 1 else 0:>8.1%}"
              f"{int((gap < 0).sum()):>3}/{len(gap):<2}{redecoded.mean():>+10.1%}{np.mean(at):>+11.1%}{col('trucks').mean():>8.2f}"
              f"{int(col('infeasible_routes').sum()):>8}")
    print("\ntime, speed-up, calls: medians. vs packer: mean distance change on the same instances (negative = shorter routes).\n"
          "redecoded: final order reloaded by the packer-only decoder. equal time: against the packer-only GA stopped at the same runtime.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings", nargs="+", default=DEFAULT)
    ap.add_argument("--instances", type=int, default=10)
    ap.add_argument("--first-seed", type=int, default=800, help="instance seeds; 800-899 is the validation split")
    ap.add_argument("--test-set", type=Path, help="use the first --instances of this file instead of generated ones")
    ap.add_argument("--ga-seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--gens", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--out", type=Path, default=Path("results/predictors_in_ga_dev.jsonl"))
    ap.add_argument("--resume", action="store_true", help="keep the runs already in --out and do only the missing ones")
    ap.add_argument("--report-only", action="store_true")
    a = ap.parse_args()

    if not a.report_only:
        insts = (load_instances(a.test_set)[:a.instances] if a.test_set
                 else [generate_instance(50, a.first_seed + i) for i in range(a.instances)])
        jobs = [(i, GAConfig(gens=a.gens, seed=s), m) for i in insts for s in a.ga_seeds for m in a.settings]
        if a.resume and a.out.exists():
            have = {(r["instance"], r["config"]["seed"], r["config"]["gens"], r["method"])
                    for r in map(json.loads, a.out.read_text(encoding="utf-8").splitlines())}
            jobs = [j for j in jobs if (j[0]["name"], j[1].seed, j[1].gens, j[2]) not in have]
        print(f"{len(jobs)} GA runs on {a.workers} workers -> {a.out}", flush=True)
        start = time.perf_counter()
        with ProcessPoolExecutor(a.workers) as pool, a.out.open("a" if a.resume else "w", encoding="utf-8") as f:
            futures = [pool.submit(job, *j) for j in jobs]
            for n, fut in enumerate(as_completed(futures), 1):
                r = fut.result()
                f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"  [{n}/{len(jobs)}] {r['instance']} {r['method']}: {r['total_distance']:.0f}, {r['trucks']} trucks, "
                      f"{r['runtime_seconds']:.1f}s", flush=True)
        print(f"wall clock {(time.perf_counter() - start) / 60:.1f} min")
    rows = [json.loads(line) for line in a.out.read_text(encoding="utf-8").splitlines()]
    rows.sort(key=lambda r: (a.settings.index(r["method"]) if r["method"] in a.settings else 99))
    summarise(rows)


if __name__ == "__main__":
    main()
