"""Does routing3l/ga_proposed.py behave exactly like the dissertation's proposed model?

Runs both on the same problems with the same random seed, with the original 48-box truck limit and
the original loading check. Every generation's best score and the final routes must be the same.
(The packer-limit version used for comparisons differs only in the truck limit.)

Needs a copy of https://github.com/KanuTomer/Dissertation-3L-SDVRP (checked with commit 11599cf).

Example:
    python scripts/check_proposed_port.py --dissertation ../Dissertation/Dissertation-3L-SDVRP
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing3l.ga_baseline_c import GAConfig  # noqa: E402
from routing3l.ga_proposed import BoxLimit, Loaded, ProposedGA  # noqa: E402
from routing3l.instances import Instance, generate_instance  # noqa: E402

SEED = 2_100_000  # development problems used only here


def compare(repo: str, folder: str, customers: int, scale: float, seed: int, gens: int) -> str:
    sys.dont_write_bytecode = True
    sys.path.insert(0, repo)
    from comparison_models.common.loaders.route_evaluator import evaluate_route
    from comparison_models.proposed_model.ga_runner import GARunner

    data = generate_instance(customers, SEED + seed, scale)
    path = Path(folder) / f"{customers}_{scale}_{seed}.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    old = GARunner({"gens": gens, "seed": seed}).run(str(path))

    def load(route: list[int]) -> Loaded:
        r = evaluate_route(str(path), route)
        return Loaded(r["feasible"], r["boxes_total"], r["boxes_packed"], r["fill_rate"])

    inst = Instance(data)
    new = ProposedGA(inst, BoxLimit(inst), load, GAConfig(gens=gens, seed=seed)).run()
    old_routes = [r["route"] for r in old["best_info"]["routes"]]
    gap = max(abs(a - b) for a, b in zip(old["history"] + [old["best_score"]], new["history"] + [new["best_score"]]))
    first = next((i for i, (a, b) in enumerate(zip(old["history"], new["history"])) if abs(a - b) > 1e-6), None)
    same = gap < 1e-6 and old_routes == new["routes"]
    return (f"{'same' if same else 'DIFFERENT'}: {customers} customers, box scale {scale}, seed {seed}: largest score gap {gap:.1e}, "
            f"{len(old_routes)} trucks, {old['best_info']['infeasible_count']} overloaded, final step used: "
            f"{old['best_info']['chosen_split_strategy']}" + ("" if same else f", first differs in generation {first}"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dissertation", type=Path, required=True)
    ap.add_argument("--gens", type=int, default=10)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    jobs = [(n, scale, seed) for n in (20, 50, 100) for scale in (1.0, 2.3) for seed in range(1, 5)]
    with tempfile.TemporaryDirectory() as folder, ProcessPoolExecutor(a.workers) as pool:
        futures = [pool.submit(compare, str(a.dissertation.resolve()), folder, *job, a.gens) for job in jobs]
        lines = [f.result() for f in futures]
    print("\n".join(lines))
    bad = sum(line.startswith("DIFFERENT") for line in lines)
    print(f"{len(lines) - bad} of {len(lines)} runs are the same")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
