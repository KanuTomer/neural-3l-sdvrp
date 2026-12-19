"""Stage 1, step 4: train the neural fit predictor on the GPU and compare it with the simple rules.

Trains FitNet (routing3l/fit_model.py) on the train split, keeps the epoch with the best
validation log-loss, then reports on the test split with the same checks as
scripts/fit_baselines.py, next to the 14-feature logistic model. Finally it times
inference on the CPU (one thread, as inside a GA worker).

Example:
    python scripts/train_fit_model.py --epochs 40
    python scripts/train_fit_model.py --epochs 1 --limit-trucks 2000   # quick test
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing3l.fit_eval import classification, load_split, simulate_boundary  # noqa: E402
from routing3l.fit_features import box_features  # noqa: E402
from routing3l.fit_model import FitNet, predict_rows, trucks_from_rows  # noqa: E402

BOUNDARY_TAUS = [0.3, 0.5, 0.7]


def logistic_b(data: dict) -> np.ndarray:
    m = json.loads(Path("results/fit_baselines.json").read_text())["B_14_features"]
    x = box_features(data["dims"], data["nbox"], data["ncust"])
    z = ((x - np.array(m["mean"])) / np.array(m["std"])) @ np.array(m["weights"]) + m["bias"]
    return 1 / (1 + np.exp(-z))


def report(name: str, p: np.ndarray, data: dict) -> None:
    c = classification(p, data["label"], data["offset"])
    print(f"  {name}: accuracy {c['accuracy']:.1%}, near the limit {c['accuracy_hard']:.1%}, log-loss "
          f"{c['log_loss']:.3f}, wrongly 'fits' {c['false_fit_rate']:.1%}, wrongly 'no' {c['false_nofit_rate']:.1%}")
    for r in simulate_boundary(p, data, BOUNDARY_TAUS):
        print(f"      tau {r['tau']:.1f}: packer speed-up {r['packer_speedup']:.2f}x; trucks ended early "
              f"{r['trucks_ended_early']:.1%} (-{r['customers_lost_per_truck']:.3f} cust/truck), later "
              f"{r['trucks_ended_later']:.1%} (+{r['customers_gained_per_truck']:.3f}); past data {r['ran_past_data']:.1%}")


def time_cpu(model: FitNet) -> None:
    torch.set_num_threads(1)
    cpu = copy.deepcopy(model).cpu().eval()
    rng = np.random.default_rng(0)
    for trucks, boxes in [(1, 40), (1, 80), (80, 80)]:
        dims = torch.as_tensor(rng.integers(100, 1800, size=(trucks, boxes, 3)), dtype=torch.int16)
        with torch.no_grad():
            for _ in range(5):
                cpu(dims)
            t = time.perf_counter()
            reps = 50
            for _ in range(reps):
                cpu(dims)
        ms = (time.perf_counter() - t) / reps * 1000
        print(f"  CPU, 1 thread: {trucks} truck(s) x {boxes} boxes -> {ms:.2f} ms per call "
              f"({ms / trucks:.3f} ms per truck)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=256, help="trucks per batch")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--limit-trucks", type=int, help="use only the first N training trucks (quick test)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/fit_model.pt"))
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = {s: load_split(s) for s in ("train", "val", "test")}
    t = time.perf_counter()
    trucks = {s: trucks_from_rows(d) for s, d in data.items()}
    if a.limit_trucks:
        trucks["train"] = {k: v[: a.limit_trucks] for k, v in trucks["train"].items()}
    print(f"device {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'cpu'}); trucks: "
          + ", ".join(f"{s} {len(v['dims'])}" for s, v in trucks.items()) + f" (grouped in {time.perf_counter() - t:.0f}s)")

    dims_all = torch.as_tensor(trucks["train"]["dims"], device=device)
    tgt_all = torch.as_tensor(trucks["train"]["target"], device=device)
    model = FitNet(a.d_model, a.layers).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-2)
    steps = a.epochs * ((len(dims_all) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)

    best = (float("inf"), None, -1)
    start = time.perf_counter()
    for epoch in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(dims_all), device=device)
        total, count = 0.0, 0
        for s in range(0, len(perm), a.batch):
            idx = perm[s:s + a.batch]
            dims, tgt = dims_all[idx], tgt_all[idx]
            T = int((dims[..., 0] > 0).sum(1).max())
            dims, tgt = dims[:, :T], tgt[:, :T]
            logits = model(dims)
            m = tgt >= 0
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[m], tgt[m].float())
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * int(m.sum())
            count += int(m.sum())
        p_val = predict_rows(model, trucks["val"], len(data["val"]["label"]), device)
        c = classification(p_val, data["val"]["label"], data["val"]["offset"])
        mark = ""
        if c["log_loss"] < best[0]:
            best = (c["log_loss"], copy.deepcopy(model.state_dict()), epoch)
            mark = " *"
        print(f"epoch {epoch:>3}: train loss {total / count:.4f}; val log-loss {c['log_loss']:.4f}, accuracy "
              f"{c['accuracy']:.1%}, near the limit {c['accuracy_hard']:.1%} ({time.perf_counter() - start:.0f}s){mark}")

    model.load_state_dict(best[1])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best[1], "d_model": a.d_model, "layers": a.layers, "epoch": best[2]}, a.out)
    print(f"\nbest epoch {best[2]} (val log-loss {best[0]:.4f}) saved to {a.out}")

    print("\n== test split")
    d = data["test"]
    report("14-feature logistic", logistic_b(d), d)
    report("FitNet             ", predict_rows(model, trucks["test"], len(d["label"]), device), d)
    print("\n== inference cost")
    time_cpu(model)


if __name__ == "__main__":
    main()
