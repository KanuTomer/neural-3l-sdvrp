"""Stage 6: a second opinion on our answers to the published problems.

The normal checker (packer.validate_rules) was written together with the packer, so both could share one
misunderstanding. This one uses nothing from routing3l. It reads the published file itself and works on a
model of the truck made of 1 cm cubes, following the wording of Bortfeldt and Yi's paper (section 3.2):

  F1-F3  a route visits different customers; every box travels exactly once, on a truck that visits its customer
  FP1-3  boxes lie inside the truck, parallel to its walls, and never overlap (no cube holds two boxes)
  C1     the load weighs at most the truck's limit
  C2     drive the route and unload it: when a customer's turn comes, no box of a later customer may be in the
         space between its boxes and the rear door, or anywhere above them. Unloaded boxes are then removed.
  C3     heights stay as given; a box may only turn on the floor
  C4     at least 75% of the base of a box above the floor touches boxes below
  C5     nothing but fragile boxes stands on a fragile box

An answer is the JSON of routing3l.solve.solve() for the problem.

    python scripts/independent_check.py data/published/answers/*.json
"""
from __future__ import annotations

import argparse
import json
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ZIP = Path(__file__).resolve().parent.parent / "data" / "published" / "supplementary-material-for-ejor.zip"


def read_problem(text: str) -> dict[str, Any]:
    """The published text file, in its own units (cm, kg)."""
    numbers = iter([x for line in text.splitlines() if not line.strip().startswith("//") for x in line.split()])
    whole = lambda: int(next(numbers))  # noqa: E731  (sizes and counts; a fraction would raise an error)
    whole(), whole()  # the file's own number
    n, vehicles, _, items = whole(), whole(), whole(), whole()
    limit, height, width, length = float(next(numbers)), whole(), whole(), whole()
    boxes = {}
    for _ in range(n + 1):
        node, lines = whole(), whole()
        for t in range(lines):
            h, w, l, count, fragile, kg = whole(), whole(), whole(), whole(), whole(), float(next(numbers))
            for k in range(count):
                boxes[f"c{node}_t{t}_{k}"] = {"customer": node, "h": h, "base": {(l, w), (w, l)}, "fragile": bool(fragile), "kg": kg}
    if len(boxes) != items:
        raise ValueError(f"read {len(boxes)} boxes, the file says {items}")
    distance = {}
    for a in numbers:
        a, b, d = int(a), whole(), float(next(numbers))
        distance[a, b] = distance[b, a] = d
    return {"customers": n, "vehicles": vehicles, "limit": limit, "size": (length, width, height), "boxes": boxes, "distance": distance}


def check_truck(problem: dict[str, Any], truck: dict[str, Any]) -> list[str]:
    """Load one truck cube by cube, then drive its route and unload it. Returns what is wrong."""
    errors, known = [], problem["boxes"]
    route = [s["customer"] for s in truck["stops"]]
    if not route or len(set(route)) < len(route):
        errors.append(f"F1: the route {route} is empty or visits a customer twice")
    promised = [b for s in truck["stops"] for b in s["boxes"]]
    if Counter(promised) != Counter(p["box_id"] for p in truck["boxes"]):
        errors.append("F3: the boxes in the truck are not the boxes of its stops")
    if any(known[b]["customer"] != s["customer"] for s in truck["stops"] for b in s["boxes"]):
        errors.append("F3: a stop delivers another customer's box")

    cubes, where = np.zeros(problem["size"], dtype=np.int32), []  # 0 = empty, otherwise the box's number
    for number, p in enumerate(truck["boxes"], 1):
        box = known[p["box_id"]]
        at = [round(p[k] / 10) for k in "xyzlwh"]  # our answers are in mm
        if any(abs(a * 10 - p[k]) > 1e-3 for a, k in zip(at, "xyzlwh")):
            errors.append(f"{p['box_id']}: not on whole centimetres")
        x, y, z, l, w, h = at
        if h != box["h"] or (l, w) not in box["base"]:
            errors.append(f"C3: {p['box_id']} is {l}x{w}x{h}")
        if min(x, y, z) < 0 or any(a + b > c for a, b, c in zip((x, y, z), (l, w, h), problem["size"])):
            errors.append(f"FP1: {p['box_id']} is outside the truck")
            return errors
        space = cubes[x:x + l, y:y + w, z:z + h]
        if space.any():
            errors.append(f"FP2: {p['box_id']} overlaps another box")
        space[...] = number
        where.append((x, y, z, l, w, h))

    load = [known[p["box_id"]] for p in truck["boxes"]]
    if sum(b["kg"] for b in load) > problem["limit"] + 1e-6:
        errors.append("C1: too heavy")
    fragile = np.array([False] + [b["fragile"] for b in load])
    owner = np.array([0] + [b["customer"] for b in load], dtype=np.int16)
    for p, box, (x, y, z, l, w, h) in zip(truck["boxes"], load, where):
        if z:
            below = cubes[x:x + l, y:y + w, z - 1]
            if 4 * np.count_nonzero(below) < 3 * l * w:
                errors.append(f"C4: {p['box_id']} rests on {np.count_nonzero(below) / (l * w):.0%} of its base")
            if not box["fragile"] and fragile[below].any():
                errors.append(f"C5: {p['box_id']} stands on a fragile box")

    cubes = owner[cubes]  # from here on a cube only says whose box it holds
    for customer in route:
        mine = [(p["box_id"], at) for p, b, at in zip(truck["boxes"], load, where) if b["customer"] == customer]
        for name, (x, y, z, l, w, h) in mine:
            for what, space in (("the door", cubes[x + l:, y:y + w, z:z + h]), ("the space above", cubes[x:x + l, y:y + w, z + h:])):
                if ((space != 0) & (space != customer)).any():
                    errors.append(f"C2: a later customer's box is between {name} (customer {customer}) and {what}")
        for _, (x, y, z, l, w, h) in mine:
            cubes[x:x + l, y:y + w, z:z + h] = 0
    if cubes.any():
        errors.append("C2: the truck is not empty at the end of its route")
    return errors


def check_answer(problem: dict[str, Any], answer: dict[str, Any]) -> dict[str, Any]:
    trucks = answer["routes"]
    errors = [f"truck {i}: {e}" for i, t in enumerate(trucks, 1) for e in check_truck(problem, t)]
    carried = Counter(p["box_id"] for t in trucks for p in t["boxes"])
    if carried != Counter(problem["boxes"].keys()):
        errors.append("F3: some box is missing or travels twice")
    sites = [[0, *(s["customer"] for s in t["stops"]), 0] for t in trucks]
    distance = sum(problem["distance"][a, b] for r in sites for a, b in zip(r, r[1:]) if a != b)
    if len(trucks) != answer["trucks"] or abs(distance - answer["total_distance"]) > 1e-3:
        errors.append(f"we said {answer['trucks']} trucks and {answer['total_distance']:.1f}, but it is {len(trucks)} and {distance:.1f}")
    shuttles = answer["direct_trips"]  # listed first; the paper doesn't count them as visits of the split plan
    visits = Counter(Counter(s["customer"] for t in trucks[shuttles:] for s in t["stops"]).values())
    return {"trucks": len(trucks), "distance": round(distance, 1), "direct_trips": shuttles,
            "customers_by_visits": dict(sorted(visits.items())), "errors": errors}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("answers", nargs="+", type=Path)
    with zipfile.ZipFile(ZIP) as z:
        files = {Path(f).stem: f for f in z.namelist() if f.endswith(".txt")}
        for path in parser.parse_args().answers:
            answer = json.loads(path.read_text(encoding="utf-8"))
            row = check_answer(read_problem(z.read(files[answer["problem"]]).decode("latin1")), answer)
            print(f"{path.stem}: {'OK' if not row['errors'] else 'WRONG'}", json.dumps({**row, "errors": row["errors"][:5]}), flush=True)


if __name__ == "__main__":
    main()
