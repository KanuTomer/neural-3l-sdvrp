"""Stage 1, step 3: simple fit predictors to beat before trying a neural network.

  A. volume rule: logistic regression on total box volume only
     (P(fit) falls as the boxes fill more of the truck);
  B. logistic regression on 14 hand-made features (routing3l/fit_features.py).

Both are fitted on the train split, and results are reported on validation and test.
Weights are saved to results/fit_baselines.json so the GA can use them later.

Example:
    python scripts/fit_baselines.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from routing3l.fit_eval import classification, load_split, simulate_boundary, simulate_trust_no  # noqa: E402
from routing3l.fit_features import FEATURE_NAMES, box_features  # noqa: E402

TAUS = [0.02, 0.05, 0.10, 0.20]
BOUNDARY_TAUS = [0.3, 0.5, 0.7]


def fit_logistic(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Standardise features, then fit weights by minimising log-loss (LBFGS, small L2 penalty)."""
    mean, std = x.mean(0), x.std(0) + 1e-8
    xt = torch.tensor((x - mean) / std, dtype=torch.float64)
    yt = torch.tensor(y, dtype=torch.float64)
    w = torch.zeros(x.shape[1], dtype=torch.float64, requires_grad=True)
    b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(xt @ w + b, yt) + 1e-4 * (w ** 2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return w.detach().numpy(), float(b.item()), mean, std


def predict(x: np.ndarray, w: np.ndarray, b: float, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(((x - mean) / std) @ w + b)))


def main() -> None:
    data = {s: load_split(s) for s in ("train", "val", "test")}
    feats = {s: box_features(d["dims"], d["nbox"], d["ncust"]) for s, d in data.items()}
    y = data["train"]["label"].astype(np.float64)

    models = {"A_volume_only": [0], "B_14_features": list(range(len(FEATURE_NAMES)))}
    saved = {}
    for name, cols in models.items():
        t = time.perf_counter()
        w, b, mean, std = fit_logistic(feats["train"][:, cols], y)
        fit_s = time.perf_counter() - t
        saved[name] = {"features": [FEATURE_NAMES[c] for c in cols], "weights": w.tolist(), "bias": b,
                       "mean": mean.tolist(), "std": std.tolist()}
        print(f"\n== {name} (fitted in {fit_s:.1f}s)")
        for split in ("val", "test"):
            d = data[split]
            p = predict(feats[split][:, cols], w, b, mean, std)
            c = classification(p, d["label"], d["offset"])
            print(f"  {split:>4}: accuracy {c['accuracy']:.1%}, on the hard part {c['accuracy_hard']:.1%}, "
                  f"log-loss {c['log_loss']:.3f}, wrongly 'fits' {c['false_fit_rate']:.1%} of no-fits, "
                  f"wrongly 'no' {c['false_nofit_rate']:.1%} of fits")
        p = predict(feats["test"][:, cols], w, b, mean, std)
        print("  test, decoder simulation of 'trust no, verify yes':")
        for r in simulate_trust_no(p, data["test"], TAUS):
            print(f"    tau {r['tau']:.2f}: packer calls kept {r['packer_calls_kept']:.0%}, packer time kept "
                  f"{r['packer_time_kept']:.0%} (speed-up {r['packer_speedup']:.2f}x), trucks ended early "
                  f"{r['trucks_ended_early']:.1%}, customers lost per truck {r['customers_lost_per_truck']:.3f}")
        print("  test, decoder simulation of 'predict the limit, verify that route':")
        for r in simulate_boundary(p, data["test"], BOUNDARY_TAUS):
            print(f"    tau {r['tau']:.1f}: packer calls kept {r['packer_calls_kept']:.0%}, time kept "
                  f"{r['packer_time_kept']:.0%} (speed-up {r['packer_speedup']:.2f}x); trucks ended early "
                  f"{r['trucks_ended_early']:.1%} (-{r['customers_lost_per_truck']:.3f} cust/truck), later "
                  f"{r['trucks_ended_later']:.1%} (+{r['customers_gained_per_truck']:.3f}); past data {r['ran_past_data']:.1%}")
        if name == "B_14_features":
            order = np.argsort(-np.abs(w))
            print("  largest standardised weights: " + ", ".join(f"{FEATURE_NAMES[cols[i]]} {w[i]:+.2f}" for i in order[:5]))

    # Perfect predictor (the packer's own answers) for reference.
    d = data["test"]
    r = simulate_trust_no(d["label"].astype(float), d, [0.5])[0]
    print(f"\n== perfect predictor, test: skip-no only: packer time kept {r['packer_time_kept']:.0%} "
          f"(speed-up {r['packer_speedup']:.2f}x)")
    r = simulate_boundary(d["label"].astype(float), d, [0.5])[0]
    print(f"   predict the limit: packer time kept {r['packer_time_kept']:.0%} (speed-up {r['packer_speedup']:.2f}x), "
          f"early {r['trucks_ended_early']:.1%}, later {r['trucks_ended_later']:.1%}")

    Path("results/fit_baselines.json").write_text(json.dumps(saved, indent=1))


if __name__ == "__main__":
    main()
