"""Hand-made features describing a set of boxes, for the simple fit predictors.

Works on the padded arrays from scripts/build_fit_dataset.py: dims [N, MAX_BOXES, 3] in mm
(zero rows are padding) and nbox [N]. Every box is rotated so its sides are sorted
largest-first, and the truck's sides are sorted the same way (4000, 1800, 1800), so each
box's "a, b, c" can be compared with the truck's longest, middle and shortest side.
"""
from __future__ import annotations

import numpy as np

from routing3l.instances import CONTAINER

TRUCK = np.sort(np.array([CONTAINER["L"], CONTAINER["W"], CONTAINER["H"]]))[::-1]  # 4000, 1800, 1800

FEATURE_NAMES = [
    "volume_fraction", "volume_fraction_sq", "boxes", "customers",
    "max_a", "max_b", "max_c", "mean_a", "mean_b", "mean_c",
    "wide_boxes", "tall_boxes", "big_face_area", "small_face_area",
]


def box_features(dims: np.ndarray, nbox: np.ndarray, ncust: np.ndarray) -> np.ndarray:
    """Return float32 features [N, len(FEATURE_NAMES)]."""
    d = np.sort(dims.astype(np.float64), axis=2)[:, :, ::-1] / TRUCK  # sides as truck fractions, a >= b >= c
    mask = (dims[:, :, 0] > 0).astype(np.float64)
    n = np.maximum(nbox.astype(np.float64), 1)
    a, b, c = d[:, :, 0], d[:, :, 1], d[:, :, 2]
    vol = (a * b * c * mask).sum(1)
    feats = [
        vol,
        vol ** 2,
        nbox / 50.0,
        ncust / 20.0,
        a.max(1), b.max(1), c.max(1),
        (a * mask).sum(1) / n, (b * mask).sum(1) / n, (c * mask).sum(1) / n,
        ((b > 0.5) * mask).sum(1) / 10.0,   # middle side over half the truck width: two can't sit side by side
        ((c > 1 / 3) * mask).sum(1) / 10.0,  # shortest side over a third of the height: hard to stack 3 high
        (a * b * mask).sum(1),              # largest faces, as a fraction of the truck's floor
        (b * c * mask).sum(1),              # smallest faces, as a fraction of the truck's cross-section
    ]
    return np.stack(feats, axis=1).astype(np.float32)
