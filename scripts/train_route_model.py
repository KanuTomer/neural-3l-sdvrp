"""Stage 2: train the neural route builder with reinforcement learning.

Each step: make new random problems, let the model solve each one N times (once from every
starting customer, choosing at random by its own probabilities), then make the choices of
shorter-than-average solutions more likely and those of longer-than-average ones less likely.
The average over the N tries of the same problem is the yardstick, so no solutions to copy
are needed.

A stage 1 network stands in for the packer during training. Every --eval-minutes the model
is scored on fixed development problems twice: with that network, and with the real packer.
If only the first score improves, the model is exploiting the network's mistakes.
The saved model is the one with the best *packer* score.

Seeds: training from 10,000,000 (never repeated), development 2,000,000+, test 1,000,000+ (not used here).

The learning rate falls smoothly from --lr to a twentieth of it over the run: big steps first, then fine
adjustments. Progress is saved at every scoring in <out>.last.pt; --resume continues from there.

With --check compiled there is no stand-in: the packer itself, as compiled code, answers during training
(stage 3, routing3l/compiled_check.py).

With --split the model may split orders (stage 3); --orders large gives every customer 10-18 boxes.

Stage 5d: --rules gives the problems weights, fragile boxes and the loading rules, and sends orders too
big for one truck out as direct trips first; the model then learns on what is left. It needs --check
compiled (the stand-in networks don't know the rules). --orders mixed makes problems shaped like the
published ones. --fit chooses the fit helper whose guesses the model reads (e.g. results/fit_mlp_rules.npz).
--max-boxes leaves out problems with more boxes than that: the packer takes most of the time, and far more of it
on big problems. --no-baselines skips the classical methods' scores, which are slow on big problems.
With --goal trucks, the tries of one problem differ far more in trucks than in distance, so the model hardly hears about
distance; --distance-weight makes distance count more while learning. The scores and the saved model stay trucks first.

Example:
    python scripts/train_route_model.py --minutes 5 --out results/route_R20_short.pt
    python scripts/train_route_model.py --minutes 10 --orders large --split --check compiled --batch 128 --out results/route_L20_split.pt
    python scripts/train_route_model.py --minutes 90 --eval-minutes 5 --out results/route_R20.pt --resume
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing3l.compiled_check import CompiledCheck, SplitCompiledCheck  # noqa: E402
from routing3l.heuristics import METHODS, MOVE_METHODS, run_heuristic  # noqa: E402
from routing3l.instances import GRID, Instance, generate_instance, make_realistic  # noqa: E402
from routing3l.solution import direct_trips  # noqa: E402
from routing3l.route_model import GOALS, RouteNet, build_routes, plan_cost  # noqa: E402
from routing3l.simulator import (  # noqa: E402
    FitNetCheck, InstanceBatch, MLPCheck, PackerCheck, SplitMLPCheck, SplitPackerCheck)

TRAIN_SEED, DEV_SEED = 10_000_000, 2_000_000
NEXT_TRY = 100_000_000  # added to a seed whose problem is too big; keeps training and development seeds apart
CHECKS = {"mlp": MLPCheck, "fitnet": FitNetCheck, "packer": PackerCheck, "compiled": CompiledCheck}
SPLIT_CHECKS = {"mlp": SplitMLPCheck, "packer": SplitPackerCheck, "compiled": SplitCompiledCheck}


def make_problem(seed: int, customers: int, orders: str, rules: bool, max_boxes: int | None = None) -> dict:
    """One training or development problem. With rules: what is left after the direct trips.
    With max_boxes: problems with more boxes (counted before the direct trips) are drawn again."""
    data = generate_instance(customers, seed, orders=orders)
    tries = 1
    while max_boxes and len(data["boxes"]) > max_boxes:
        if tries == 1000:
            raise ValueError(f"No problem with at most {max_boxes} boxes in {tries} tries; raise --max-boxes")
        data = generate_instance(customers, seed + tries * NEXT_TRY, orders=orders)
        tries += 1
    return direct_trips(Instance(make_realistic(data)))[1] if rules else data


@torch.no_grad()
def evaluate(model: RouteNet, batch: InstanceBatch, check, fit: MLPCheck, goal: str = "distance") -> dict[str, float]:
    """Greedy solutions from every start. one: average distance over starts; best: the distance and trucks
    of the best of the N by the goal; cost: that plan's cost (with goal "distance", the same as best)."""
    model.eval()
    sim, _ = build_routes(model, batch, check, fit, greedy=True)
    model.train()
    best = plan_cost(sim, goal).min(1)
    return {"one": sim.distance.mean().item(), "best": sim.distance.gather(1, best.indices[:, None]).mean().item(),
            "trucks": sim.trucks.gather(1, best.indices[:, None]).double().mean().item(),
            "cost": best.values.mean().item()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--customers", type=int, default=20)
    ap.add_argument("--minutes", type=float, default=5, help="training time, not counting scoring")
    ap.add_argument("--eval-minutes", type=float, default=1)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--orders", choices=("normal", "large", "mixed"), default="normal")
    ap.add_argument("--rules", action="store_true", help="loading rules and direct trips (stage 5d); needs --check compiled")
    ap.add_argument("--max-boxes", type=int, help="leave out problems with more boxes than this")
    ap.add_argument("--no-baselines", action="store_true", help="don't score the classical methods first")
    ap.add_argument("--fit", type=Path, default=Path("results/fit_mlp.npz"), help="the fit helper the model reads")
    ap.add_argument("--goal", choices=GOALS, default="distance",
                    help="what the model learns to lower: distance (stages 2-4) or trucks, then distance (stage 5d)")
    ap.add_argument("--distance-weight", type=float, default=1.0,
                    help="with --goal trucks: how many times distance counts in the training cost")
    ap.add_argument("--split", action="store_true", help="let trucks take part of an order (not with --check fitnet)")
    ap.add_argument("--check", choices=CHECKS, default="fitnet")
    ap.add_argument("--tau", type=float, default=0.5, help="the stand-in says 'fits' from this probability up")
    ap.add_argument("--dev", type=int, default=64, help="development instances")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", type=Path, help="start from this saved model's weights")
    ap.add_argument("--resume", action="store_true", help="continue from <out>.last.pt if it exists")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    checks = SPLIT_CHECKS if a.split else CHECKS
    if a.check not in checks:
        ap.error(f"--split works with --check {' or '.join(checks)}")
    if a.rules and a.check != "compiled":
        ap.error("--rules needs --check compiled: only the packer knows the loading rules")
    if a.distance_weight != 1 and a.goal != "trucks":
        ap.error("--distance-weight needs --goal trucks")
    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = RouteNet(split=a.split).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    if a.init:
        model.start_from(torch.load(a.init, map_location=device, weights_only=True)["state_dict"])
    fit = MLPCheck(a.fit, device=device)
    last = a.out.with_suffix(".last.pt")
    print(f"{device}; {sum(p.numel() for p in model.parameters()):,} parameters; {a.customers} customers, {a.orders} orders, "
          f"{'splitting' if a.split else 'whole orders'}; "
          f"batch {a.batch} x {a.customers} tries; loading check {a.check}, tau {a.tau}; "
          f"{'loading rules, ' if a.rules else ''}{f'at most {a.max_boxes} boxes, ' if a.max_boxes else ''}fit helper {a.fit}; goal {a.goal}, "
          f"distance weight {a.distance_weight:g}")

    with ProcessPoolExecutor(a.workers) as pool:
        real = a.check in ("packer", "compiled")
        check = (checks[a.check](tau=a.tau, device=device) if not real else
                 checks["packer"](pool) if a.check == "packer" else checks["compiled"]())
        make = partial(make_problem, customers=a.customers, orders=a.orders, rules=a.rules, max_boxes=a.max_boxes)
        dev_data = list(pool.map(make, range(DEV_SEED, DEV_SEED + a.dev), chunksize=4))
        dev = InstanceBatch(dev_data, device)
        for m in [] if a.no_baselines else [*METHODS, *(MOVE_METHODS if a.split else ())]:
            rows = list(pool.map(run_heuristic, dev_data, [m] * a.dev, chunksize=4))
            print(f"  development, {m:<18} {np.mean([r['total_distance'] for r in rows]):7.0f}, "
                  f"{np.mean([r['trucks'] for r in rows]):.2f} trucks")

        history, best, step, spent = [], float("inf"), 0, 0.0
        if a.resume and last.exists():
            saved = torch.load(last, map_location=device, weights_only=True)
            model.load_state_dict(saved["state_dict"])
            opt.load_state_dict(saved["optimizer"])
            history, best, step, spent = saved["history"], saved["best"], saved["step"], saved["spent"]
            print(f"resuming at step {step}, {spent / 60:.1f} min")

        def score() -> None:
            nonlocal best
            minutes = spent / 60
            t = time.perf_counter()
            guess = evaluate(model, dev, check, fit, a.goal)
            packer = guess if real else evaluate(model, dev, checks["packer"](pool), fit, a.goal)
            history.append({"step": step, "minutes": minutes, "stand_in": guess, "packer": packer})
            mark = ""
            if packer["cost"] < best:
                best, mark = packer["cost"], " *"
                torch.save({"config": model.config, "state_dict": model.state_dict(), "customers": a.customers, "goal": a.goal,
                            "step": step, "args": {k: str(v) for k, v in vars(a).items()}}, a.out)
            torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(), "history": history, "best": best,
                        "step": step, "spent": spent}, last)
            a.out.with_suffix(".json").write_text(json.dumps(history, indent=1), encoding="utf-8")
            print(f"step {step:>6} ({minutes:5.1f} min): packer: one try {packer['one']:6.0f}, best of {a.customers} "
                  f"{packer['best']:6.0f}, {packer['trucks']:.2f} trucks | stand-in: {guess['one']:6.0f}, {guess['best']:6.0f}, "
                  f"{guess['trucks']:.2f} trucks | scored in {time.perf_counter() - t:.0f}s{mark}", flush=True)

        def order_problems(step: int):
            first = TRAIN_SEED + step * a.batch
            return pool.map(make, range(first, first + a.batch), chunksize=8)

        if step == 0:
            score()
        next_eval = spent / 60 + a.eval_minutes
        upcoming = order_problems(step)
        while spent < a.minutes * 60:
            t = time.perf_counter()
            batch, upcoming = InstanceBatch(list(upcoming), device), order_problems(step + 1)
            sim, logp = build_routes(model, batch, check, fit, greedy=False)
            if a.goal == "distance":
                cost = (sim.distance / GRID).float()
            else:
                cost = plan_cost(sim, a.goal, a.distance_weight).float()
            advantage = cost - cost.mean(1, keepdim=True)  # below zero = better than this problem's average
            loss = (advantage / (advantage.std() + 1e-6) * logp).mean()
            part = min(spent / (a.minutes * 60), 1.0)
            for group in opt.param_groups:
                group["lr"] = a.lr * (0.05 + 0.95 * (1 + math.cos(math.pi * part)) / 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            spent += time.perf_counter() - t
            if spent / 60 >= next_eval or spent >= a.minutes * 60:
                score()
                next_eval += a.eval_minutes
        print(f"{spent / step:.3f}s per step; peak GPU memory {torch.cuda.max_memory_allocated() / 1e6 if device == 'cuda' else 0:.0f} MB; "
              f"best packer score saved to {a.out}")


if __name__ == "__main__":
    main()
