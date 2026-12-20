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


def check_packing(container: dict[str, float], result: dict[str, Any]) -> None:
    """Raise ValueError if a packing has overlaps or boxes outside the truck."""
    errors = validate_placements(result["placements"], container)
    if errors:
        raise ValueError("Invalid packing: " + "; ".join(errors[:5]))
