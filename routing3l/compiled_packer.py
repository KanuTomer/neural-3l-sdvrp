"""The packer as compiled code: the same answers as pack_best_of_4 (packer.py), much sooner.

numba turns these functions into machine code the first time they run, and saves the result. Every
method searches with this version, so their run times can be compared. packer.py stays the reference:
it checks every final solution, and tests/test_compiled_check.py compares the two.
"""
from __future__ import annotations

import time
from typing import Any

import numpy as np
from numba import njit

from routing3l.packer import EPSILON, STATS


@njit(cache=True)
def _all_placed(dims, order, n, truck, spaces) -> bool:
    """First fit, as in place_boxes_in_container. `spaces` is the list of free spaces, kept back to front."""
    spaces[0, 0], spaces[0, 1], spaces[0, 2] = truck[0], truck[1], truck[2]
    count = 1
    for i in range(n):
        a, b, c = dims[order[i], 0], dims[order[i], 1], dims[order[i], 2]
        placed = False
        for s in range(count - 1, -1, -1):
            sl, sw, sh = spaces[s, 0], spaces[s, 1], spaces[s, 2]
            least, l, w, h = np.inf, 0.0, 0.0, 0.0
            for x, y, z in ((a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)):
                if x <= sl + EPSILON and y <= sw + EPSILON and z <= sh + EPSILON:
                    leftover = max(sl - x, 0.0) * max(sw - y, 0.0) * max(sh - z, 0.0)
                    if leftover < least:
                        least, l, w, h = leftover, x, y, z
            if least == np.inf:
                continue
            for t in range(s, count - 1):
                spaces[t, 0], spaces[t, 1], spaces[t, 2] = spaces[t + 1, 0], spaces[t + 1, 1], spaces[t + 1, 2]
            count -= 1
            for x, y, z in ((l, w, sh - h), (l, sw - w, sh), (sl - l, sw, sh)):  # top, front, right
                if x > EPSILON and y > EPSILON and z > EPSILON:
                    spaces[count, 0], spaces[count, 1], spaces[count, 2] = x, y, z
                    count += 1
            placed = True
            break
        if not placed:
            return False
    return True


@njit(cache=True)
def _fits(dims, boxes, n, truck, order, key, spaces) -> bool:
    """Do these boxes (row numbers in dims) fit, in any of the packer's 4 orderings?"""
    if _all_placed(dims, boxes, n, truck, spaces):
        return True
    for kind in range(3):  # by volume, by footprint, by height; largest first, ties in the given order
        for i in range(n):
            a, b, c = dims[boxes[i], 0], dims[boxes[i], 1], dims[boxes[i], 2]
            k = a * b * c if kind == 0 else a * b if kind == 1 else c
            j = i
            while j > 0 and key[j - 1] < k:
                key[j], order[j] = key[j - 1], order[j - 1]
                j -= 1
            key[j], order[j] = k, boxes[i]
        if _all_placed(dims, order, n, truck, spaces):
            return True
    return False


def fits_best_of_4(container: dict[str, float], boxes: list[dict[str, Any]]) -> bool:
    """The same answer as pack_best_of_4(...)["feasible"]."""
    start = time.perf_counter()
    n = len(boxes)
    dims = np.array([(b["length"], b["width"], b["height"]) for b in boxes], np.float64).reshape(n, 3)
    truck = np.array([container[k] for k in "LWH"], np.float64)
    fits = bool(_fits(dims, np.arange(n), n, truck, np.empty(n, np.int64), np.empty(n), np.empty((3 * n + 1, 3))))
    STATS.calls += 1
    STATS.seconds += time.perf_counter() - start
    return fits
