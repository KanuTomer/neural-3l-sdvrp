"""Stage 1, step 4b: train the tiny running-totals MLP and compare its accuracy and CPU cost.

Same data, same checks and same test report as scripts/train_fit_model.py. The MLP is trained
with PyTorch on the GPU, then exported to .npz and evaluated *and timed* with the NumPy
inference code (routing3l/fit_mlp.py) the GA would use.

Example:
    python scripts/train_fit_mlp.py --hidden 64 --epochs 30
    python scripts/train_fit_mlp.py --epochs 1 --limit-rows 50000   # quick test
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")  # time NumPy on one thread, as inside a GA worker
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse  # noqa: E402
import copy  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing3l.fit_eval import classification, load_split  # noqa: E402
from routing3l.fit_mlp import FEATURE_NAMES, NumpyFitMLP, running_features  # noqa: E402
from routing3l.fit_model import trucks_from_rows  # noqa: E402
from scripts.train_fit_model import logistic_b, report  # noqa: E402


def row_features(data: dict) -> np.ndarray:
    """Running totals at the last box of every dataset row -> [N, 14]."""
    tr = trucks_from_rows(data)
    x = np.full((len(data["label"]), len(FEATURE_NAMES)), np.nan, dtype=np.float32)
    for s in range(0, len(tr["dims"]), 8192):
        f = running_features(tr["dims"][s:s + 8192])
        rows = tr["row"][s:s + 8192]
        sel = rows >= 0
        x[rows[sel]] = f[sel]
    assert not np.isnan(x).any()
    return x


def make_mlp(n_in: int, hidden: int, depth: int) -> nn.Sequential:
    layers, w = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(w, hidden), nn.ReLU()]
        w = hidden
    return nn.Sequential(*layers, nn.Linear(w, 1))


def export(model: nn.Sequential, mean: np.ndarray, std: np.ndarray, path: Path) -> None:
    lin = [m for m in model if isinstance(m, nn.Linear)]
    arrs = {"mean": mean, "std": std, "n_layers": np.array(len(lin))}
    for i, m in enumerate(lin, 1):
        arrs[f"w{i}"] = m.weight.detach().cpu().numpy().T.copy()
        arrs[f"b{i}"] = m.bias.detach().cpu().numpy().copy()
    np.savez(path, **arrs)


def time_numpy(net: NumpyFitMLP, rng: np.random.Generator) -> None:
    x1 = running_features(rng.integers(100, 1800, size=(1, 3)))[0][None]  # one prefix
    for name, fn in [
        ("1 prefix, totals already known", lambda: net.prob(x1)),
        ("1 truck x 40 boxes, from raw boxes", (lambda d: lambda: net.prob(running_features(d)))(rng.integers(100, 1800, size=(40, 3)))),
        ("1 truck x 80 boxes, from raw boxes", (lambda d: lambda: net.prob(running_features(d)))(rng.integers(100, 1800, size=(80, 3)))),
        ("80 trucks x 80 boxes, batched", (lambda d: lambda: net.prob(running_features(d)))(rng.integers(100, 1800, size=(80, 80, 3)))),
    ]:
        for _ in range(20):
            fn()
        reps = 2000 if "80 trucks" not in name else 100
        t = time.perf_counter()
        for _ in range(reps):
            fn()
        us = (time.perf_counter() - t) / reps * 1e6
        per = f" ({us / 80:.1f} us per truck)" if "80 trucks" in name else ""
        print(f"  NumPy, 1 thread: {name}: {us:.1f} us per call{per}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hidden", type=int, default=64)
    ap.add_argument("--depth", type=int, default=2, help="hidden layers")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--limit-rows", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("results/fit_mlp.npz"))
    ap.add_argument("--data-tags", nargs="+", default=[""],
                    help="dataset files to join, e.g. _rules_normal _rules_large (stage 5d)")
    ap.add_argument("--baseline", type=Path, help="also score this saved MLP (.npz) on the same test split")
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = {s: load_split(s, tags=tuple(a.data_tags)) for s in ("train", "val", "test")}
    t = time.perf_counter()
    X = {s: row_features(d) for s, d in data.items()}
    print(f"features built in {time.perf_counter() - t:.0f}s; rows: " + ", ".join(f"{s} {len(x)}" for s, x in X.items()))

    xtr, ytr = X["train"], data["train"]["label"].astype(np.float32)
    if a.limit_rows:
        xtr, ytr = xtr[: a.limit_rows], ytr[: a.limit_rows]
    mean, std = xtr.mean(0), xtr.std(0) + 1e-6
    xt = torch.as_tensor((xtr - mean) / std, device=device)
    yt = torch.as_tensor(ytr, device=device)
    xv = torch.as_tensor((X["val"] - mean) / std, device=device)

    model = make_mlp(xtr.shape[1], a.hidden, a.depth).to(device)
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(xt) + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)

    best = (float("inf"), None, -1)
    start = time.perf_counter()
    for epoch in range(1, a.epochs + 1):
        model.train()
        perm = torch.randperm(len(xt), device=device)
        total = 0.0
        for s in range(0, len(perm), a.batch):
            idx = perm[s:s + a.batch]
            loss = nn.functional.binary_cross_entropy_with_logits(model(xt[idx]).squeeze(-1), yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.no_grad():
            pv = torch.sigmoid(model(xv).squeeze(-1)).cpu().numpy()
        c = classification(pv, data["val"]["label"], data["val"]["offset"])
        mark = ""
        if c["log_loss"] < best[0]:
            best = (c["log_loss"], copy.deepcopy(model.state_dict()), epoch)
            mark = " *"
        print(f"epoch {epoch:>3}: train loss {total / len(xt):.4f}; val log-loss {c['log_loss']:.4f}, accuracy "
              f"{c['accuracy']:.1%}, near the limit {c['accuracy_hard']:.1%} ({time.perf_counter() - start:.0f}s){mark}")

    model.load_state_dict(best[1])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    export(model, mean, std, a.out)
    print(f"\nbest epoch {best[2]} (val log-loss {best[0]:.4f}) saved to {a.out}")

    # Everything from here on uses the NumPy inference code, not PyTorch.
    net = NumpyFitMLP(a.out)
    with torch.no_grad():
        p_torch = torch.sigmoid(model(torch.as_tensor((X["test"] - mean) / std, device=device)).squeeze(-1)).cpu().numpy()
    p_np = net.prob(X["test"])
    print(f"NumPy vs PyTorch, max |dP| on test: {np.abs(p_np - p_torch).max():.2e}")

    print("\n== test split")
    d = data["test"]
    report("14-feature logistic", logistic_b(d), d)
    report(f"MLP {a.depth}x{a.hidden:<11}", p_np, d)
    if a.baseline:
        report(f"baseline {a.baseline.name}", NumpyFitMLP(a.baseline).prob(X["test"]), d)
    print("\n== inference cost")
    time_numpy(net, np.random.default_rng(0))


if __name__ == "__main__":
    main()
