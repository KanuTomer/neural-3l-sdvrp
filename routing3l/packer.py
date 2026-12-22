"""The single 3D packer used for every comparison in this project.

The placement code (``place_boxes_in_container`` and helpers) is copied unchanged from
GA-based-Truck-Loading@0d8cfa5, truck_loading/packing/packer.py. ``pack_best_of_4`` is the
same best-of-4-orderings wrapper the demo GA uses (truck_loading/ga/proposed.py).

What it checks: boxes stay inside the truck, never overlap, and may rotate to any of the
6 axis-aligned orientations. What it does NOT check: weight, support from below, unloading
order, fragility or "this side up". "Feasible" therefore means "this heuristic can load it",
not "a perfect packer could load it".
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import combinations
from typing import Any

ORIENTATIONS: tuple[tuple[str, str, str], ...] = (
    ("l", "w", "h"),
    ("l", "h", "w"),
    ("w", "l", "h"),
    ("w", "h", "l"),
    ("h", "l", "w"),
    ("h", "w", "l"),
)
EPSILON = 1e-6


@dataclass(frozen=True)
class FreeSpace:
    x: float
    y: float
    z: float
    l: float
    w: float
    h: float

    def fits(self, l: float, w: float, h: float) -> bool:
        return l <= self.l + EPSILON and w <= self.w + EPSILON and h <= self.h + EPSILON


def _box_dims(box: dict[str, Any]) -> dict[str, float]:
    return {"l": float(box["length"]), "w": float(box["width"]), "h": float(box["height"])}


def try_place_box_in_space(box: dict[str, Any], free_space: FreeSpace) -> tuple[float, float, float] | None:
    dims = _box_dims(box)
    candidates: list[tuple[float, tuple[float, float, float]]] = []
    for orientation in ORIENTATIONS:
        l = dims[orientation[0]]
        w = dims[orientation[1]]
        h = dims[orientation[2]]
        if free_space.fits(l, w, h):
            leftover = max(free_space.l - l, 0) * max(free_space.w - w, 0) * max(free_space.h - h, 0)
            candidates.append((leftover, (l, w, h)))
    if not candidates:
        return None
    candidates.sort(key=lambda candidate: candidate[0])
    return candidates[0][1]


def place_boxes_in_container(
    container: dict[str, float],
    boxes: list[dict[str, Any]],
    max_boxes: int | None = None,
) -> tuple[list[dict[str, float | str]], float, int]:
    """Place boxes with a deterministic first-fit free-space heuristic (unchanged copy)."""
    free_spaces = [FreeSpace(0, 0, 0, float(container["L"]), float(container["W"]), float(container["H"]))]
    placements: list[dict[str, float | str]] = []
    packed_volume = 0.0

    for box in boxes:
        if max_boxes is not None and len(placements) >= max_boxes:
            break

        for index, free_space in enumerate(free_spaces):
            chosen = try_place_box_in_space(box, free_space)
            if chosen is None:
                continue

            l, w, h = chosen
            placements.append(
                {"box_id": str(box["box_id"]), "x": free_space.x, "y": free_space.y, "z": free_space.z,
                 "l": l, "w": w, "h": h}
            )
            packed_volume += l * w * h

            right = FreeSpace(free_space.x + l, free_space.y, free_space.z, free_space.l - l, free_space.w, free_space.h)
            front = FreeSpace(free_space.x, free_space.y + w, free_space.z, l, free_space.w - w, free_space.h)
            top = FreeSpace(free_space.x, free_space.y, free_space.z + h, l, w, free_space.h - h)
            children = [s for s in (right, front, top) if s.l > EPSILON and s.w > EPSILON and s.h > EPSILON]
            del free_spaces[index]
            free_spaces = children + free_spaces
            break

    return placements, packed_volume, len(placements)


def placement_inside_container(placement: dict[str, Any], container: dict[str, float]) -> bool:
    return (
        float(placement["x"]) >= -EPSILON
        and float(placement["y"]) >= -EPSILON
        and float(placement["z"]) >= -EPSILON
        and float(placement["x"]) + float(placement["l"]) <= float(container["L"]) + EPSILON
        and float(placement["y"]) + float(placement["w"]) <= float(container["W"]) + EPSILON
        and float(placement["z"]) + float(placement["h"]) <= float(container["H"]) + EPSILON
    )


def placements_overlap(first: dict[str, Any], second: dict[str, Any]) -> bool:
    return not (
        float(first["x"]) + float(first["l"]) <= float(second["x"]) + EPSILON
        or float(second["x"]) + float(second["l"]) <= float(first["x"]) + EPSILON
        or float(first["y"]) + float(first["w"]) <= float(second["y"]) + EPSILON
        or float(second["y"]) + float(second["w"]) <= float(first["y"]) + EPSILON
        or float(first["z"]) + float(first["h"]) <= float(second["z"]) + EPSILON
        or float(second["z"]) + float(second["h"]) <= float(first["z"]) + EPSILON
    )


def validate_placements(placements: list[dict[str, Any]], container: dict[str, float]) -> list[str]:
    errors: list[str] = []
    for placement in placements:
        if not placement_inside_container(placement, container):
            errors.append(f"Box {placement.get('box_id')} exceeds container bounds.")
    for first, second in combinations(placements, 2):
        if placements_overlap(first, second):
            errors.append(f"Boxes {first.get('box_id')} and {second.get('box_id')} overlap.")
    return errors


# --- Best-of-4 wrapper (same strategies as the demo GA) -------------------------------

def _volume(box: dict[str, Any]) -> float:
    return float(box["length"]) * float(box["width"]) * float(box["height"])


def _orderings(boxes: list[dict[str, Any]]) -> list[tuple[str, list[dict[str, Any]]]]:
    return [
        ("original_order", list(boxes)),
        ("volume_desc", sorted(boxes, key=_volume, reverse=True)),
        ("footprint_desc", sorted(boxes, key=lambda b: float(b["length"]) * float(b["width"]), reverse=True)),
        ("height_desc", sorted(boxes, key=lambda b: float(b["height"]), reverse=True)),
    ]


class PackerStats:
    """Counts packer calls and time, so we can see how much of a GA run is packing."""

    def __init__(self) -> None:
        self.calls = 0
        self.seconds = 0.0


STATS = PackerStats()


def pack_best_of_4(container: dict[str, float], boxes: list[dict[str, Any]]) -> dict[str, Any]:
    """Try 4 box orderings; keep the one placing most boxes (ties: most volume).

    Stops early once an ordering places every box. Raises if the result is geometrically
    invalid: a broken packer must stop the run, never be counted as feasible.
    """
    start = time.perf_counter()
    best: dict[str, Any] | None = None
    for strategy, ordered in _orderings(boxes):
        placements, packed_volume, placed = place_boxes_in_container(container, ordered)
        if best is None or (placed, packed_volume) > (best["placed_count"], best["packed_volume"]):
            best = {"placements": placements, "packed_volume": packed_volume,
                    "placed_count": placed, "strategy": strategy}
        if placed == len(boxes):
            break
    STATS.calls += 1
    STATS.seconds += time.perf_counter() - start
    assert best is not None
    best["feasible"] = best["placed_count"] == len(boxes)
    return best


def fits_best_of_4(container: dict[str, float], boxes: list[dict[str, Any]]) -> bool:
    """The same answer as pack_best_of_4(...)["feasible"], several times faster.

    It makes the same placements, but keeps only the sizes of the free spaces (not their positions),
    and gives up on an ordering at the first box that has no space. tests/test_split.py compares the
    two. Final solutions are still confirmed by pack_best_of_4."""
    start = time.perf_counter()
    fits = any(_all_placed(container, ordered) for _, ordered in _orderings(boxes))
    STATS.calls += 1
    STATS.seconds += time.perf_counter() - start
    return fits


def _all_placed(container: dict[str, float], boxes: list[dict[str, Any]]) -> bool:
    spaces = [(float(container["L"]), float(container["W"]), float(container["H"]))]
    for box in boxes:
        a, b, c = float(box["length"]), float(box["width"]), float(box["height"])
        longest = max(a, b, c) - EPSILON
        for index, (sl, sw, sh) in enumerate(spaces):
            if longest > sl and longest > sw and longest > sh:
                continue
            least, chosen = None, None
            for l, w, h in ((a, b, c), (a, c, b), (b, a, c), (b, c, a), (c, a, b), (c, b, a)):
                if l <= sl + EPSILON and w <= sw + EPSILON and h <= sh + EPSILON:
                    leftover = max(sl - l, 0) * max(sw - w, 0) * max(sh - h, 0)
                    if least is None or leftover < least:
                        least, chosen = leftover, (l, w, h)
            if chosen is None:
                continue
            l, w, h = chosen
            spaces[index:index + 1] = []
            spaces[:0] = [s for s in ((sl - l, sw, sh), (l, sw - w, sh), (l, w, sh - h))
                          if s[0] > EPSILON and s[1] > EPSILON and s[2] > EPSILON]
            break
        else:
            return False
    return True


def check_packing(container: dict[str, float], result: dict[str, Any], rules: "Rules | None" = None,
                  boxes: list[dict[str, Any]] | None = None) -> None:
    """Raise ValueError if a packing has overlaps or boxes outside the truck, or breaks a loading rule."""
    errors = validate_placements(result["placements"], container)
    if rules is not None:
        errors += validate_rules(result["placements"], container, rules, boxes or [])
    if errors:
        raise ValueError("Invalid packing: " + "; ".join(errors[:5]))


# --- Loading rules (stage 5) -----------------------------------------------------------
#
# The published 3L-SDVRP (Bortfeldt and Yi, EJOR 2020) follows the Gendreau rules:
#   C1 weight     the boxes in a truck weigh at most container["max_weight"]
#   C2 unloading  the truck is loaded from the rear door at x = L. If stop s is visited before stop t, no box of
#                 t lies between a box of s and the door, or on top of it, so every stop's boxes slide out
#   C3 upright    a box keeps its height; it may only turn on the floor (2 orientations, not 6)
#   C4 support    a box above the floor rests on boxes covering at least 75% of its base
#   C5 fragile    only fragile boxes may stand on a fragile box
# With rules=None everything works exactly as before. With rules, packing goes stop by stop.

UPRIGHT: tuple[tuple[str, str, str], ...] = (("l", "w", "h"), ("w", "l", "h"))


@dataclass(frozen=True)
class Rules:
    upright: bool = True     # C3
    lifo: bool = True        # C2
    fragility: bool = True   # C5
    weight: bool = True      # C1, when the container has a max_weight
    support: float = 0.75    # C4: the share of a box's base that must rest on boxes or the floor
    packer: str = "points"   # "points": extreme points, a box may rest on several boxes (_place_points);
                             # "guillotine": free spaces, a box rests on one box only (_place_route)


GENDREAU = Rules()


@dataclass(frozen=True)
class RuleSpace(FreeSpace):
    on_fragile: bool = False  # the box this space stands on is fragile


def _weight(boxes: list[dict[str, Any]]) -> float:
    return sum(float(b.get("weight", 0.0)) for b in boxes)


def _too_heavy(container: dict[str, float], boxes: list[dict[str, Any]], rules: Rules) -> bool:
    return rules.weight and "max_weight" in container and _weight(boxes) > float(container["max_weight"]) + EPSILON


def _blocks_door(earlier: dict[str, Any], later: dict[str, Any]) -> bool:
    """Is `later` (a box of a stop visited later) between `earlier` and the rear door, or on top of it?"""
    def apart(a: str, la: str) -> bool:
        return (float(earlier[a]) + float(earlier[la]) <= float(later[a]) + EPSILON
                or float(later[a]) + float(later[la]) <= float(earlier[a]) + EPSILON)
    behind = (float(later["x"]) >= float(earlier["x"]) + float(earlier["l"]) - EPSILON
              and not apart("y", "w") and not apart("z", "h"))
    above = (float(later["z"]) >= float(earlier["z"]) + float(earlier["h"]) - EPSILON
             and not apart("x", "l") and not apart("y", "w"))
    return behind or above


def _place_route(container: dict[str, float], loading: list[tuple[int, list[dict[str, Any]]]],
                 rules: Rules) -> list[dict[str, Any]] | None:
    """Place every box, stop by stop in loading order (last visit first). None if a box finds no space.

    Free spaces are tried nearest the cabin first (lowest x, then z, then y), so the truck fills from the
    front toward the door. A box goes in the first space where it fits, in the orientation leaving the least
    room, and only where the rules allow it.
    """
    spaces = [RuleSpace(0, 0, 0, float(container["L"]), float(container["W"]), float(container["H"]))]
    placed: list[dict[str, Any]] = []
    turns = UPRIGHT if rules.upright else ORIENTATIONS
    for stop, boxes in loading:
        for box in boxes:
            fragile = bool(box.get("fragile", False))
            dims = _box_dims(box)
            for space in sorted(spaces, key=lambda s: (s.x, s.z, s.y)):
                if rules.fragility and space.on_fragile and not fragile:
                    continue
                best = None
                for turn in turns:
                    l, w, h = dims[turn[0]], dims[turn[1]], dims[turn[2]]
                    if space.fits(l, w, h):
                        leftover = max(space.l - l, 0) * max(space.w - w, 0) * max(space.h - h, 0)
                        if best is None or leftover < best[0]:
                            best = (leftover, l, w, h)
                if best is None:
                    continue
                _, l, w, h = best
                spot = {"box_id": str(box["box_id"]), "x": space.x, "y": space.y, "z": space.z,
                        "l": l, "w": w, "h": h, "stop": stop, "fragile": fragile}
                if rules.lifo and any(p["stop"] > stop and _blocks_door(spot, p) for p in placed):
                    continue
                placed.append(spot)
                spaces.remove(space)
                spaces += [s for s in (
                    RuleSpace(space.x + l, space.y, space.z, space.l - l, space.w, space.h, space.on_fragile),
                    RuleSpace(space.x, space.y + w, space.z, l, space.w - w, space.h, space.on_fragile),
                    RuleSpace(space.x, space.y, space.z + h, l, w, space.h - h, fragile),
                ) if s.l > EPSILON and s.w > EPSILON and s.h > EPSILON]
                break
            else:
                return None
    return placed


def _inside(v: float, low: float, size: float) -> bool:
    """low <= v < low + size, with the packer's tolerance."""
    return low - EPSILON <= v < low + size - EPSILON


def _project(point: tuple[float, float, float], axis: int, placed: list[dict[str, Any]]) -> float:
    """Slide the point backward along one axis (0 x, 1 y, 2 z) until it meets a box face or the wall at 0."""
    keys = (("x", "l"), ("y", "w"), ("z", "h"))
    reach = 0.0
    for q in placed:
        end = float(q[keys[axis][0]]) + float(q[keys[axis][1]])
        if end <= point[axis] + EPSILON and end > reach and all(
                _inside(point[a], float(q[keys[a][0]]), float(q[keys[a][1]])) for a in range(3) if a != axis):
            reach = end
    return reach


def _place_points(container: dict[str, float], loading: list[tuple[int, list[dict[str, Any]]]],
                  rules: Rules) -> list[dict[str, Any]] | None:
    """Extreme points with deepest-bottom-left fill: the stronger packer (stage 5).

    Candidate spots start at the cabin's bottom corner. Each placed box adds its three outer corners, each also
    slid back along the two other axes until it meets a box or a wall (Crainic, Perboli and Tadei, 2008), so
    gaps between boxes become spots too. A box takes the first spot, nearest the cabin, then lowest, then
    leftmost, in the first orientation where it is inside the truck, overlaps nothing, rests on at least
    `rules.support` of its base (summed over all boxes below it), stands on no fragile box unless it is
    fragile, and keeps every stop's boxes free to slide out of the door. None if some box finds no spot.
    """
    L, W, H = float(container["L"]), float(container["W"]), float(container["H"])
    points: list[tuple[float, float, float, int]] = [(0.0, 0.0, 0.0, 0)]
    seq = 1
    placed: list[dict[str, Any]] = []
    turns = UPRIGHT if rules.upright else ORIENTATIONS
    for stop, boxes in loading:
        for box in boxes:
            fragile = bool(box.get("fragile", False))
            dims = _box_dims(box)
            spot = None
            for x, y, z, _ in sorted(points, key=lambda p: (p[0], p[2], p[1], p[3])):
                for turn in turns:
                    l, w, h = dims[turn[0]], dims[turn[1]], dims[turn[2]]
                    if x + l > L + EPSILON or y + w > W + EPSILON or z + h > H + EPSILON:
                        continue
                    trial = {"x": x, "y": y, "z": z, "l": l, "w": w, "h": h}
                    if any(placements_overlap(trial, q) for q in placed):
                        continue
                    if z > EPSILON:
                        area, on_fragile = 0.0, False
                        for q in placed:
                            if abs(float(q["z"]) + float(q["h"]) - z) <= EPSILON:
                                dx = min(x + l, q["x"] + q["l"]) - max(x, q["x"])
                                dy = min(y + w, q["y"] + q["w"]) - max(y, q["y"])
                                if dx > EPSILON and dy > EPSILON:
                                    area += dx * dy
                                    on_fragile = on_fragile or q["fragile"]
                        if area < rules.support * l * w - EPSILON or (rules.fragility and on_fragile and not fragile):
                            continue
                    # A fragile box may also not slide in under a box already placed that isn't fragile (stage 5d fix).
                    if rules.fragility and fragile and any(
                            not q["fragile"] and abs(float(q["z"]) - (z + h)) <= EPSILON
                            and min(x + l, q["x"] + q["l"]) - max(x, q["x"]) > EPSILON
                            and min(y + w, q["y"] + q["w"]) - max(y, q["y"]) > EPSILON for q in placed):
                        continue
                    trial |= {"box_id": str(box["box_id"]), "stop": stop, "fragile": fragile}
                    if rules.lifo and any(q["stop"] > stop and _blocks_door(trial, q) for q in placed):
                        continue
                    spot = trial
                    break
                if spot is not None:
                    break
            if spot is None:
                return None
            placed.append(spot)
            x, y, z, l, w, h = spot["x"], spot["y"], spot["z"], spot["l"], spot["w"], spot["h"]
            points = [p for p in points if not (_inside(p[0], x, l) and _inside(p[1], y, w) and _inside(p[2], z, h))]
            for corner, slides in (((x + l, y, z), (1, 2)), ((x, y + w, z), (0, 2)), ((x, y, z + h), (0, 1))):
                for new in [corner] + [tuple(_project(corner, a, placed) if a == s else corner[a] for a in range(3))
                                       for s in slides]:
                    if new[0] < L - EPSILON and new[1] < W - EPSILON and new[2] < H - EPSILON \
                            and not any(p[:3] == new for p in points):
                        points.append((*new, seq))
                        seq += 1
    return placed


def pack_route(container: dict[str, float], stops: list[list[dict[str, Any]]], rules: Rules | None) -> dict[str, Any]:
    """Pack one truck whose stops are visited in this order. Without rules, exactly pack_best_of_4.

    With rules, the last stop is loaded first. The 4 orderings of pack_best_of_4 are tried, each applied inside
    every stop; the first that places every box wins.
    """
    boxes = [b for stop in stops for b in stop]
    if rules is None:
        return pack_best_of_4(container, boxes)
    start = time.perf_counter()
    result = {"placements": [], "packed_volume": 0.0, "placed_count": 0, "strategy": None, "feasible": False}
    if not _too_heavy(container, boxes, rules):
        for strategy in range(4):
            loading = [(s, _orderings(stops[s])[strategy][1]) for s in reversed(range(len(stops)))]
            place = _place_points if rules.packer == "points" else _place_route
            placed = place(container, loading, rules)
            if placed is not None:
                result = {"placements": placed, "packed_volume": sum(p["l"] * p["w"] * p["h"] for p in placed),
                          "placed_count": len(placed), "strategy": _orderings([])[strategy][0], "feasible": True}
                break
    STATS.calls += 1
    STATS.seconds += time.perf_counter() - start
    return result


def validate_rules(placements: list[dict[str, Any]], container: dict[str, float], rules: Rules,
                   boxes: list[dict[str, Any]]) -> list[str]:
    """Check C1-C5 on a finished packing, independently of how it was made.

    Each placement needs its "stop" (visit order in the route); `boxes` gives the boxes' sizes, weights and
    fragility by box_id.
    """
    errors: list[str] = []
    by_id = {str(b["box_id"]): b for b in boxes}
    loaded = [by_id[str(p["box_id"])] for p in placements]
    if _too_heavy(container, loaded, rules):
        errors.append(f"The load weighs {_weight(loaded):.0f}, more than {container['max_weight']:.0f}.")
    for p, box in zip(placements, loaded):
        if rules.upright and abs(float(p["h"]) - float(box["height"])) > EPSILON:
            errors.append(f"Box {p['box_id']} is not upright.")
        if float(p["z"]) <= EPSILON:
            continue
        resting = [q for q in placements if q is not p
                   and abs(float(q["z"]) + float(q["h"]) - float(p["z"])) <= EPSILON]
        area = 0.0
        for q in resting:
            dx = min(float(p["x"]) + float(p["l"]), float(q["x"]) + float(q["l"])) - max(float(p["x"]), float(q["x"]))
            dy = min(float(p["y"]) + float(p["w"]), float(q["y"]) + float(q["w"])) - max(float(p["y"]), float(q["y"]))
            if dx > EPSILON and dy > EPSILON:
                area += dx * dy
                if rules.fragility and by_id[str(q["box_id"])].get("fragile") and not box.get("fragile"):
                    errors.append(f"Box {p['box_id']} stands on fragile box {q['box_id']}.")
        if area < rules.support * float(p["l"]) * float(p["w"]) - EPSILON:
            errors.append(f"Box {p['box_id']} is supported on {area / (float(p['l']) * float(p['w'])):.0%} of its base.")
    if rules.lifo:
        for p in placements:
            for q in placements:
                if q["stop"] > p["stop"] and _blocks_door(p, q):
                    errors.append(f"Box {q['box_id']} (stop {q['stop']}) blocks box {p['box_id']} (stop {p['stop']}).")
    return errors
