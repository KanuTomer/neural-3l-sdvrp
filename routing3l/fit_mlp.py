"""A tiny, cheap fit predictor: a small MLP on running totals only (no attention).

Why: FitNet (fit_model.py) is accurate but costs about as much CPU time as a packer call.
This model only sees running totals of the truck so far (volume, largest sides, counts of
wide/tall boxes, ...). Running totals can be updated in O(1) per added box, and the MLP is
two small matrix products, so inference runs in plain NumPy in microseconds.

Features are computed in NumPy for both training and inference, so the GA uses exactly the
same numbers the network was trained on.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from routing3l.fit_features import TRUCK

FEATURE_NAMES = [
    "vol", "vol^2", "n/50", "max a", "max b", "max c",
    "wide(b>1/2)/10", "tall(c>1/3)/10", "sum ab", "sum bc", "sum ac",
    "long(a>1/2)/10", "sum c/10", "max ab",
]


def running_features(dims: np.ndarray, truck: np.ndarray | None = None) -> np.ndarray:
    """dims [..., T, 3] in mm (zero rows = padding) -> running totals [..., T, 14].

    Position t describes boxes 0..t. Box sides are sorted largest-first and divided by the
    truck's sorted sides, so the packer's rotations don't matter. `truck` is the truck's sides,
    sorted largest-first, broadcastable to dims (stage 5d: each problem's own truck); by default
    the generator's 4000 x 1800 x 1800 mm truck.
    """
    truck = TRUCK.astype(np.float32) if truck is None else np.asarray(truck, dtype=np.float32)
    d = np.sort(dims.astype(np.float32), axis=-1)[..., ::-1] / truck
    m = (dims[..., 0] > 0).astype(np.float32)
    a, b, c = d[..., 0] * m, d[..., 1] * m, d[..., 2] * m
    ab, bc, ac = a * b, b * c, a * c
    cvol = np.cumsum(ab * c, axis=-1)
    f = [
        cvol, cvol ** 2, np.cumsum(m, axis=-1) / 50.0,
        np.maximum.accumulate(a, axis=-1), np.maximum.accumulate(b, axis=-1), np.maximum.accumulate(c, axis=-1),
        np.cumsum(b > 0.5, axis=-1) / 10.0, np.cumsum(c > 1 / 3, axis=-1) / 10.0,
        np.cumsum(ab, axis=-1), np.cumsum(bc, axis=-1), np.cumsum(ac, axis=-1),
        np.cumsum(a > 0.5, axis=-1) / 10.0, np.cumsum(c, axis=-1) / 10.0,
        np.maximum.accumulate(ab, axis=-1),
    ]
    return np.stack(f, axis=-1).astype(np.float32)


class NumpyFitMLP:
    """Inference in plain NumPy. Weights come from scripts/train_fit_mlp.py (.npz)."""

    def __init__(self, path: str | Path) -> None:
        w = np.load(path)
        # Fold the input standardisation into the first layer: (x - mu)/sd @ W = x @ (W/sd) - (mu/sd) @ W
        sd, mu = w["std"], w["mean"]
        self.w1 = (w["w1"] / sd[:, None]).astype(np.float64)
        self.b1 = (w["b1"] - (mu / sd) @ w["w1"]).astype(np.float64)
        self.layers = [(w[f"w{i}"].astype(np.float64), w[f"b{i}"].astype(np.float64))
                       for i in range(2, int(w["n_layers"]) + 1)]

    def logit(self, x: np.ndarray) -> np.ndarray:
        """x [..., 14] running totals -> logit of P(fits) [...]."""
        h = np.maximum(x @ self.w1 + self.b1, 0.0)
        for i, (w, b) in enumerate(self.layers):
            h = h @ w + b
            if i < len(self.layers) - 1:
                h = np.maximum(h, 0.0)
        return h[..., 0]

    def prob(self, x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(self.logit(x), -60.0, 60.0)))
