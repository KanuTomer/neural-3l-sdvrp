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

MAX_KINDS = 52  # kinds of box _route_points keeps notes for (the bits a float64 holds exactly)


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


@njit(cache=True)
def _blocks(sx, sy, sz, sl, sw, sh, p):
    """_blocks_door in packer.py: does placed box p (a later stop) lie between this spot and the door, or on it?"""
    apart_y = sy + sw <= p[1] + EPSILON or p[1] + p[4] <= sy + EPSILON
    apart_z = sz + sh <= p[2] + EPSILON or p[2] + p[5] <= sz + EPSILON
    apart_x = sx + sl <= p[0] + EPSILON or p[0] + p[3] <= sx + EPSILON
    behind = p[0] >= sx + sl - EPSILON and not apart_y and not apart_z
    above = p[2] >= sz + sh - EPSILON and not apart_x and not apart_y
    return behind or above


@njit(cache=True)
def _insert(spaces, count, x, y, z, l, w, h, on_fragile, seq):
    """Add a free space, keeping the list sorted by (x, z, y, age) as packer._place_route's sorted() does."""
    k = count
    while k > 0 and (spaces[k - 1, 0], spaces[k - 1, 2], spaces[k - 1, 1], spaces[k - 1, 7]) > (x, z, y, seq):
        spaces[k] = spaces[k - 1]
        k -= 1
    spaces[k, 0], spaces[k, 1], spaces[k, 2], spaces[k, 3] = x, y, z, l
    spaces[k, 4], spaces[k, 5], spaces[k, 6], spaces[k, 7] = w, h, on_fragile, seq
    return count + 1


@njit(cache=True)
def _route_placed(dims, stop, fragile, order, truck, upright, lifo, fragility, spaces, placed):
    """packer._place_route for one loading order: True if every box finds a space. Fills `placed` (x y z l w h stop)."""
    count = _insert(spaces, 0, 0.0, 0.0, 0.0, truck[0], truck[1], truck[2], 0.0, 0.0)
    seq, m = 1.0, 0
    turns = 2 if upright else 6
    turn = np.empty((6, 3))
    for i in range(order.shape[0]):
        b = order[i]
        a, bb, c = dims[b, 0], dims[b, 1], dims[b, 2]
        is_fragile, st = fragile[b], stop[b]
        if upright:  # packer.UPRIGHT
            turn[0, 0], turn[0, 1], turn[0, 2], turn[1, 0], turn[1, 1], turn[1, 2] = a, bb, c, bb, a, c
        else:  # packer.ORIENTATIONS
            turn[0, 0], turn[0, 1], turn[0, 2], turn[1, 0], turn[1, 1], turn[1, 2] = a, bb, c, a, c, bb
            turn[2, 0], turn[2, 1], turn[2, 2], turn[3, 0], turn[3, 1], turn[3, 2] = bb, a, c, bb, c, a
            turn[4, 0], turn[4, 1], turn[4, 2], turn[5, 0], turn[5, 1], turn[5, 2] = c, a, bb, c, bb, a
        done = False
        for s in range(count):
            if fragility and spaces[s, 6] > 0.5 and not is_fragile:
                continue
            sx, sy, sz, sl, sw, sh = spaces[s, 0], spaces[s, 1], spaces[s, 2], spaces[s, 3], spaces[s, 4], spaces[s, 5]
            least, l, w, h = np.inf, 0.0, 0.0, 0.0
            for t in range(turns):
                x, y, z = turn[t, 0], turn[t, 1], turn[t, 2]
                if x <= sl + EPSILON and y <= sw + EPSILON and z <= sh + EPSILON:
                    leftover = max(sl - x, 0.0) * max(sw - y, 0.0) * max(sh - z, 0.0)
                    if leftover < least:
                        least, l, w, h = leftover, x, y, z
            if least == np.inf:
                continue
            if lifo:
                blocked = False
                for p in range(m):
                    if placed[p, 6] > st and _blocks(sx, sy, sz, l, w, h, placed[p]):
                        blocked = True
                        break
                if blocked:
                    continue
            placed[m, 0], placed[m, 1], placed[m, 2], placed[m, 3] = sx, sy, sz, l
            placed[m, 4], placed[m, 5], placed[m, 6] = w, h, st
            m += 1
            below = spaces[s, 6]
            for t in range(s, count - 1):
                spaces[t] = spaces[t + 1]
            count -= 1
            if sl - l > EPSILON and sw > EPSILON and sh > EPSILON:  # right
                count = _insert(spaces, count, sx + l, sy, sz, sl - l, sw, sh, below, seq)
                seq += 1.0
            if l > EPSILON and sw - w > EPSILON and sh > EPSILON:  # front
                count = _insert(spaces, count, sx, sy + w, sz, l, sw - w, sh, below, seq)
                seq += 1.0
            if l > EPSILON and w > EPSILON and sh - h > EPSILON:  # top
                count = _insert(spaces, count, sx, sy, sz + h, l, w, sh - h, 1.0 if is_fragile else 0.0, seq)
                seq += 1.0
            done = True
            break
        if not done:
            return False
    return True


@njit(cache=True)
def _in(v, low, size):
    return low - EPSILON <= v < low + size - EPSILON


@njit(cache=True)
def _slide(px, py, pz, axis, placed, m):
    """packer._project: the point slid back along `axis` until it meets a box face or the wall at 0."""
    reach = 0.0
    p = (px, py, pz)
    for q in range(m):
        end = placed[q, axis] + placed[q, axis + 3]
        if end <= p[axis] + EPSILON and end > reach:
            ok = True
            for a in range(3):
                if a != axis and not _in(p[a], placed[q, a], placed[q, a + 3]):
                    ok = False
            if ok:
                reach = end
    return reach


@njit(cache=True)
def _add_point(points, count, x, y, z, seq, truck):
    """Add a candidate spot unless it is outside the truck or already there; the list stays sorted by
    (x, z, y, age), the order in which packer._place_points tries them."""
    if not (x < truck[0] - EPSILON and y < truck[1] - EPSILON and z < truck[2] - EPSILON):
        return count
    k, end = 0, count  # binary search for the first spot not before (x, z, y)
    while k < end:
        mid = (k + end) // 2
        if (points[mid, 0], points[mid, 2], points[mid, 1]) < (x, z, y):
            k = mid + 1
        else:
            end = mid
    if k < count and points[k, 0] == x and points[k, 1] == y and points[k, 2] == z:
        return count
    for i in range(count, k, -1):
        for a in range(5):
            points[i, a] = points[i - 1, a]
    points[k, 0], points[k, 1], points[k, 2], points[k, 3], points[k, 4] = x, y, z, seq, 0.0
    return count + 1


@njit(cache=True)
def _alike(dims, stop, fragile, a, b):
    """Are boxes a and b the same to the packer: same sides, stop and fragility?"""
    return (dims[a, 0] == dims[b, 0] and dims[a, 1] == dims[b, 1] and dims[a, 2] == dims[b, 2]
            and stop[a] == stop[b] and fragile[a] == fragile[b])


@njit(cache=True)
def _same_loading(dims, stop, fragile, order, other):
    """Do two loading orders give the packer the same boxes in the same sequence? Then the answer is the same."""
    for i in range(order.shape[0]):
        if order[i] != other[i] and not _alike(dims, stop, fragile, order[i], other[i]):
            return False
    return True


@njit(cache=True)
def _route_points(dims, stop, fragile, order, truck, upright, lifo, fragility, support, points, placed):
    """packer._place_points for one loading order: True if every box finds a spot.
    Fills `placed` (x y z l w h stop fragile).

    Orders hold many copies of a box, so each spot remembers (points[:, 4], one bit per kind of box) which kinds
    can never go there. Boxes are only ever added, so a spot refused for the truck's walls, an overlap, a fragile
    box or a blocked door stays refused for every copy; one refused for too little support may work later."""
    points[0] = 0.0
    count, seq, m = 1, 1.0, 0
    first_of, kinds = np.empty(MAX_KINDS, np.int64), 0  # a box of each kind seen so far
    turns = 2 if upright else 6
    turn = np.empty((6, 3))
    for i in range(order.shape[0]):
        b = order[i]
        a, bb, c = dims[b, 0], dims[b, 1], dims[b, 2]
        is_fragile, st = fragile[b], stop[b]
        kind = 0
        while kind < kinds and not _alike(dims, stop, fragile, b, first_of[kind]):
            kind += 1
        if kind == kinds and kinds < MAX_KINDS:
            first_of[kind] = b
            kinds += 1
        bit = 1 << kind if kind < MAX_KINDS else 0  # 0: no notes for this box
        if upright:  # packer.UPRIGHT
            turn[0, 0], turn[0, 1], turn[0, 2], turn[1, 0], turn[1, 1], turn[1, 2] = a, bb, c, bb, a, c
        else:  # packer.ORIENTATIONS
            turn[0, 0], turn[0, 1], turn[0, 2], turn[1, 0], turn[1, 1], turn[1, 2] = a, bb, c, a, c, bb
            turn[2, 0], turn[2, 1], turn[2, 2], turn[3, 0], turn[3, 1], turn[3, 2] = bb, a, c, bb, c, a
            turn[4, 0], turn[4, 1], turn[4, 2], turn[5, 0], turn[5, 1], turn[5, 2] = c, a, bb, c, bb, a
        found = False
        for s in range(count):
            if int(points[s, 4]) & bit:
                continue
            x, y, z = points[s, 0], points[s, 1], points[s, 2]
            never = True
            for t in range(turns):
                l, w, h = turn[t, 0], turn[t, 1], turn[t, 2]
                if x + l > truck[0] + EPSILON or y + w > truck[1] + EPSILON or z + h > truck[2] + EPSILON:
                    continue
                clash = False
                for q in range(m):  # packer.placements_overlap
                    if not (x + l <= placed[q, 0] + EPSILON or placed[q, 0] + placed[q, 3] <= x + EPSILON
                            or y + w <= placed[q, 1] + EPSILON or placed[q, 1] + placed[q, 4] <= y + EPSILON
                            or z + h <= placed[q, 2] + EPSILON or placed[q, 2] + placed[q, 5] <= z + EPSILON):
                        clash = True
                        break
                if clash:
                    continue
                if z > EPSILON:
                    area, on_fragile = 0.0, False
                    for q in range(m):
                        if abs(placed[q, 2] + placed[q, 5] - z) <= EPSILON:
                            dx = min(x + l, placed[q, 0] + placed[q, 3]) - max(x, placed[q, 0])
                            dy = min(y + w, placed[q, 1] + placed[q, 4]) - max(y, placed[q, 1])
                            if dx > EPSILON and dy > EPSILON:
                                area += dx * dy
                                on_fragile = on_fragile or placed[q, 7] > 0.5
                    if fragility and on_fragile and not is_fragile:
                        continue
                    if area < support * l * w - EPSILON:
                        never = False
                        continue
                if fragility and is_fragile:  # nor slide in under a box that isn't fragile (stage 5d fix)
                    under = False
                    for q in range(m):
                        if placed[q, 7] < 0.5 and abs(placed[q, 2] - (z + h)) <= EPSILON:
                            dx = min(x + l, placed[q, 0] + placed[q, 3]) - max(x, placed[q, 0])
                            dy = min(y + w, placed[q, 1] + placed[q, 4]) - max(y, placed[q, 1])
                            if dx > EPSILON and dy > EPSILON:
                                under = True
                                break
                    if under:
                        continue
                if lifo:
                    blocked = False
                    for q in range(m):
                        if placed[q, 6] > st and _blocks(x, y, z, l, w, h, placed[q]):
                            blocked = True
                            break
                    if blocked:
                        continue
                placed[m, 0], placed[m, 1], placed[m, 2], placed[m, 3] = x, y, z, l
                placed[m, 4], placed[m, 5], placed[m, 6] = w, h, st
                placed[m, 7] = 1.0 if is_fragile else 0.0
                m += 1
                found = True
                break
            if found:
                break
            if never and bit:
                points[s, 4] = float(int(points[s, 4]) | bit)
        if not found:
            return False
        x, y, z, l, w, h = placed[m - 1, 0], placed[m - 1, 1], placed[m - 1, 2], placed[m - 1, 3], placed[m - 1, 4], placed[m - 1, 5]
        keep = 0
        for s in range(count):  # drop the spots the new box now covers
            if not (_in(points[s, 0], x, l) and _in(points[s, 1], y, w) and _in(points[s, 2], z, h)):
                if keep < s:
                    for a in range(5):
                        points[keep, a] = points[s, a]
                keep += 1
        count = keep
        for corner in range(3):
            cx, cy, cz = (x + l, y, z) if corner == 0 else (x, y + w, z) if corner == 1 else (x, y, z + h)
            count = _add_point(points, count, cx, cy, cz, seq, truck)
            seq += 1.0
            for slide in range(3):
                if slide == corner:
                    continue  # corner 0 slides along y and z, corner 1 along x and z, corner 2 along x and y
                reach = _slide(cx, cy, cz, slide, placed, m)
                count = _add_point(points, count, reach if slide == 0 else cx, reach if slide == 1 else cy,
                                   reach if slide == 2 else cz, seq, truck)
                seq += 1.0
    return True


def _route_arrays(stops: list[list[dict[str, Any]]]):
    boxes = [b for s in stops for b in s]
    n = len(boxes)
    dims = np.array([(b["length"], b["width"], b["height"]) for b in boxes], np.float64).reshape(n, 3)
    stop = np.array([s for s, own in enumerate(stops) for _ in own], np.float64)
    fragile = np.array([bool(b.get("fragile", False)) for b in boxes], np.bool_)
    return boxes, dims, stop, fragile


def _loading_orders(stops: list[list[dict[str, Any]]]) -> list[np.ndarray]:
    """packer.pack_route's 4 loading orders as row numbers: last stop first, each stop sorted by the strategy."""
    from routing3l.packer import _orderings
    first = np.cumsum([0] + [len(s) for s in stops])
    position = [{id(b): first[s] + k for k, b in enumerate(own)} for s, own in enumerate(stops)]
    return [np.array([position[s][id(b)] for s in reversed(range(len(stops)))
                      for b in _orderings(stops[s])[strategy][1]], np.int64) for strategy in range(4)]


def pack_route_compiled(container: dict[str, float], stops: list[list[dict[str, Any]]], rules) -> np.ndarray | None:
    """The placements packer.pack_route(..., rules) makes (rows x y z l w h stop, in loading order), or None."""
    from routing3l.packer import _too_heavy
    boxes, dims, stop, fragile = _route_arrays(stops)
    if _too_heavy(container, boxes, rules):
        return None
    n = len(boxes)
    truck = np.array([container[k] for k in "LWH"], np.float64)
    if rules.packer == "points":
        points, placed = np.empty((9 * n + 1, 5)), np.empty((n, 8))
        orders = _loading_orders(stops)
        for k, order in enumerate(orders):
            if any(_same_loading(dims, stop, fragile, order, other) for other in orders[:k]):
                continue
            if _route_points(dims, stop, fragile, order, truck, rules.upright, rules.lifo, rules.fragility,
                             rules.support, points, placed):
                return placed[:, :7].copy()
        return None
    spaces, placed = np.empty((3 * n + 1, 8)), np.empty((n, 7))
    for order in _loading_orders(stops):
        if _route_placed(dims, stop, fragile, order, truck, rules.upright, rules.lifo, rules.fragility, spaces, placed):
            return placed.copy()
    return None


def fits_route(container: dict[str, float], stops: list[list[dict[str, Any]]], rules) -> bool:
    """Does this truck, visiting these stops in order, load under the rules? Same answer as packer.pack_route."""
    if rules is None:
        return fits_best_of_4(container, [b for s in stops for b in s])
    start = time.perf_counter()
    fits = pack_route_compiled(container, stops, rules) is not None
    STATS.calls += 1
    STATS.seconds += time.perf_counter() - start
    return fits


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
