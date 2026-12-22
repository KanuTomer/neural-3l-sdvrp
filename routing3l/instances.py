"""Random problem instances where 3D loading actually limits each truck.

Layout matches the dissertation's *_merged_with_boxes_norm.json files: ``customers[0]`` is
the depot, every other customer lists its ``assigned_boxes``, and ``boxes`` holds sizes in mm.

Box sizes use the dissertation's ranges (VRP/box_generator.py: length 50-800, width 50-500,
height 20-300 mm), multiplied by ``BOX_SCALE``. At 2.3x a 4.0 x 1.8 x 1.8 m truck holds about
14 customers before the packer refuses (measured during the audit), so 20-50 customers need
about 2-4 trucks.

Two kinds of order, with the same box sizes:
  normal  1-4 boxes per customer, about 4-5% of a truck (stages 1 and 2)
  large   10-18 boxes per customer, about a quarter of a truck (stage 3). Splitting an order
          between trucks hardly matters when orders are small; these are big enough for it to.
  mixed   shaped like the published instances (stage 5d, see make_mixed): a few box sizes per
          customer with many copies, and order sizes from a fraction of a percent to most of a truck.
"""

from __future__ import annotations

import json
import math
from math import hypot
import random
from dataclasses import asdict
from pathlib import Path
from typing import Any

from routing3l.packer import GENDREAU, Rules, fits_best_of_4

GENERATOR_VERSION = "0.1.0"
CONTAINER = {"L": 4000.0, "W": 1800.0, "H": 1800.0}
BOX_SCALE = 2.3
LENGTH_RANGE = (50.0, 800.0)
WIDTH_RANGE = (50.0, 500.0)
HEIGHT_RANGE = (20.0, 300.0)
BOXES_PER_CUSTOMER = (1, 4)
ORDERS = {"normal": ("R", BOXES_PER_CUSTOMER), "large": ("L", (10, 18))}  # name prefix, boxes per customer
GRID = 1000  # customer coordinates are integers in [0, GRID]


def _random_box(rng: random.Random, box_id: str, scale: float) -> dict[str, Any]:
    return {
        "box_id": box_id,
        "length": round(rng.uniform(*LENGTH_RANGE) * scale, 2),
        "width": round(rng.uniform(*WIDTH_RANGE) * scale, 2),
        "height": round(rng.uniform(*HEIGHT_RANGE) * scale, 2),
    }


MIXED_BOX_SCALE = BOX_SCALE        # sizes as in the other kinds; copies of small sizes make the typical box smaller
MIXED_SIZES = (1, 6)               # box sizes per customer
MIXED_TYPICAL = (0.03, 0.40)       # a problem's typical order, as a share of the truck (log-uniform)
MIXED_SPREAD = 1.0                 # each order varies around it: log-normal with this sigma
MIXED_ORDER = (0.002, 0.8)         # an order is kept within these shares of the truck


def make_mixed(num_customers: int, seed: int) -> dict[str, Any]:
    """Problems shaped like Bortfeldt and Yi's (stage 5d), measured on their files: each customer orders
    copies of a few box sizes, and order sizes vary widely (Shanghai 0.2% to 62% of a truck, median 7%;
    B-Y 13% to 60%, median 36%). Each problem draws a typical order size; each customer's order varies
    around it. An order may not fit one truck: use the loading rules, so solution.direct_trips sends its
    surplus out first. The same arguments always give the same result."""
    rng = random.Random(f"mixed/{seed}")
    volume = CONTAINER["L"] * CONTAINER["W"] * CONTAINER["H"]
    typical = math.exp(rng.uniform(*map(math.log, MIXED_TYPICAL)))
    depot = {"customer_id": 0, "x": rng.randint(0, GRID), "y": rng.randint(0, GRID), "is_depot": True,
             "assigned_boxes": []}
    customers, boxes = [depot], []
    for cid in range(1, num_customers + 1):
        x, y = rng.randint(0, GRID), rng.randint(0, GRID)
        share = min(max(typical * math.exp(rng.gauss(0.0, MIXED_SPREAD)), MIXED_ORDER[0]), MIXED_ORDER[1])
        sizes = [_random_box(rng, "", MIXED_BOX_SCALE) for _ in range(rng.randint(*MIXED_SIZES))]
        own, filled = [], 0.0
        while not own or filled < share * volume:
            size = rng.choice(sizes)
            own.append({**size, "box_id": f"c{cid}_b{len(own)}"})
            filled += size["length"] * size["width"] * size["height"]
        boxes.extend(own)
        customers.append({"customer_id": cid, "x": x, "y": y, "is_depot": False,
                          "assigned_boxes": [b["box_id"] for b in own]})
    return {"name": f"M{num_customers}_s{seed}", "num_customers": num_customers, "seed": seed,
            "box_scale": MIXED_BOX_SCALE, "generator_version": GENERATOR_VERSION, "orders": "mixed",
            "typical_order": typical, "container": dict(CONTAINER), "customers": customers, "boxes": boxes,
            "resampled_customers": 0}


def generate_instance(num_customers: int, seed: int, box_scale: float = BOX_SCALE, orders: str = "normal") -> dict[str, Any]:
    """Build one instance. The same arguments always give the same result."""
    if orders == "mixed":
        return make_mixed(num_customers, seed)
    prefix, boxes_per_customer = ORDERS[orders]
    rng = random.Random(seed)
    depot = {"customer_id": 0, "x": rng.randint(0, GRID), "y": rng.randint(0, GRID), "is_depot": True,
             "assigned_boxes": []}
    customers = [depot]
    boxes: list[dict[str, Any]] = []
    resampled = 0
    for cid in range(1, num_customers + 1):
        x, y = rng.randint(0, GRID), rng.randint(0, GRID)
        count = rng.randint(*boxes_per_customer)
        while True:
            own = [_random_box(rng, f"c{cid}_b{k}", box_scale) for k in range(count)]
            # Every customer must fit in an empty truck on its own, otherwise no solution exists.
            if fits_best_of_4(CONTAINER, own):
                break
            resampled += 1
        boxes.extend(own)
        customers.append({"customer_id": cid, "x": x, "y": y, "is_depot": False,
                          "assigned_boxes": [b["box_id"] for b in own]})
    return {
        "name": f"{prefix}{num_customers}_s{seed}",
        "num_customers": num_customers,
        "seed": seed,
        "box_scale": box_scale,
        "generator_version": GENERATOR_VERSION,
        "container": dict(CONTAINER),
        "customers": customers,
        "boxes": boxes,
        "resampled_customers": resampled,
    }


MAX_WEIGHT = 3500.0      # kg a 4.0 x 1.8 x 1.8 m truck may carry (a typical 14-foot light truck)
DENSITY = 250.0          # kg per cubic metre, an average for parcel freight
FRAGILE_SHARE = 0.2      # about every fifth box, as in Bortfeldt and Yi's B-Y instances


def make_realistic(data: dict[str, Any], rules: Rules = GENDREAU, max_weight: float = MAX_WEIGHT,
                   density: float = DENSITY, fragile_share: float = FRAGILE_SHARE) -> dict[str, Any]:
    """The same problem with weights, fragile boxes, a weight limit and the loading rules (stage 5).

    Each customer ships goods of one density, between half and one and a half times `density`; each box
    is fragile with probability `fragile_share`. Both are drawn from the problem's name and the customer
    number, so the same problem always gets the same values. An order may now be too big for one truck;
    solution.direct_trips sends such orders out in full trucks first. Raises ValueError only if a single box
    fits no empty truck under the rules (then the problem has no solution).
    """
    from routing3l.compiled_packer import fits_route

    boxes = {b["box_id"]: dict(b) for b in data["boxes"]}
    container = {**data["container"], "max_weight": max_weight}
    alone = []
    for c in data["customers"][1:]:
        rng = random.Random(f"{data['name']}/{c['customer_id']}")
        kg_per_mm3 = density * rng.uniform(0.5, 1.5) / 1e9
        own = [boxes[i] for i in c["assigned_boxes"]]
        for b in own:
            b["weight"] = round(b["length"] * b["width"] * b["height"] * kg_per_mm3, 2)
            b["fragile"] = rng.random() < fragile_share
        if any(not fits_route(container, [[b]], rules) for b in own):
            alone.append(c["customer_id"])
    if alone:
        raise ValueError(f"Under these rules a box of customers {alone} fits no empty truck")
    return {**data, "container": container, "boxes": list(boxes.values()), "rules": asdict(rules),
            "goal": "trucks_then_distance"}


def save_instances(instances: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(instances), encoding="utf-8")


def load_instances(path: Path) -> list[dict[str, Any]]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    return data if isinstance(data, list) else [data]


class Instance:
    """Fast lookups over an instance dict: depot position, each customer's position and boxes."""

    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data
        self.container = {k: float(v) for k, v in data["container"].items()}
        # Stage 5: the loading rules and the goal. Without "rules" everything works as in stages 1-4.
        self.rules = Rules(**data["rules"]) if data.get("rules") is not None else None
        self.goal = data.get("goal", "distance")  # or "trucks_then_distance"
        box_map = {b["box_id"]: b for b in data["boxes"]}
        depot = data["customers"][0]
        self.depot_xy = (float(depot["x"]), float(depot["y"]))
        self.customer_ids: list[int] = []
        self.xy: dict[int, tuple[float, float]] = {}
        self.boxes: dict[int, list[dict[str, Any]]] = {}
        for c in data["customers"][1:]:
            cid = c["customer_id"]
            self.customer_ids.append(cid)
            self.xy[cid] = (float(c["x"]), float(c["y"]))
            self.boxes[cid] = [box_map[b] for b in c["assigned_boxes"]]
        # Stage 5c: published problems give a table of distances (site 0 is the depot) instead of
        # straight lines between coordinates.
        self.table = data.get("distances")
        self._pos = {0: self.depot_xy, **self.xy}

    def distance(self, a: int, b: int) -> float:
        """Distance between sites a and b (0 = depot): from the table if the problem has one, else a straight line."""
        if self.table is not None:
            return self.table[a][b]
        p, q = self._pos[a], self._pos[b]
        return hypot(p[0] - q[0], p[1] - q[1])
