"""Stage 6: the second checker must catch every broken rule. The problem and the loads are made up by hand."""
import copy
import importlib.util
from pathlib import Path

import pytest

from routing3l.published import parse_published
from routing3l.solve import solve
from tests.test_published import TINY

spec = importlib.util.spec_from_file_location("independent_check", Path(__file__).parent.parent / "scripts" / "independent_check.py")
check = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check)

# Truck 200 x 100 x 100 cm, 100 kg. Customer 1: two 50 cm cubes. Customer 2: a 50 cm cube and a fragile one.
PROBLEM = check.read_problem("""// made up
1 0
2 2 3 4
100 100 100 200
0 0
1 1
50 50 50 2 0 20
2 2
50 50 50 1 0 20
50 50 50 1 1 20
0 1 3
0 2 4
1 2 5
""")


def truck(places, route=(1, 2)):
    """places: box id -> (x, y, z) in cm; every box is a 50 cm cube."""
    boxes = [{"box_id": b, **dict(zip("xyz", (10 * v for v in at))), "l": 500, "w": 500, "h": 500} for b, at in places.items()]
    return {"stops": [{"customer": c, "boxes": [b for b in places if b.startswith(f"c{c}_")]} for c in route], "boxes": boxes}


GOOD = {"c1_t0_0": (50, 0, 0), "c1_t0_1": (50, 0, 50), "c2_t0_0": (0, 0, 0), "c2_t1_0": (0, 0, 50)}


def test_a_good_load_passes():
    assert check.check_truck(PROBLEM, truck(GOOD)) == []


@pytest.mark.parametrize("rule, change", [
    ("FP1", {"c1_t0_0": (160, 0, 0)}),
    ("FP2", {"c1_t0_1": (50, 0, 20)}),
    ("C2", {"c1_t0_0": (0, 50, 0), "c1_t0_1": (0, 50, 50), "c2_t0_0": (100, 50, 0), "c2_t1_0": (100, 0, 0)}),  # before the door
    ("C2", {"c1_t0_1": (100, 0, 0), "c2_t0_0": (50, 0, 50), "c2_t1_0": (0, 0, 0)}),                              # on top
    ("C4", {"c1_t0_1": (63, 0, 50)}),                                                                            # 74% supported
    ("C5", {"c2_t0_0": (0, 0, 50), "c2_t1_0": (0, 0, 0)}),
])
def test_each_broken_rule_is_caught(rule, change):
    errors = check.check_truck(PROBLEM, truck({**GOOD, **change}))
    assert errors and all(e.startswith(rule) for e in errors)


def test_support_of_three_quarters_is_enough():
    assert check.check_truck(PROBLEM, truck({**GOOD, "c1_t0_1": (62, 0, 50)})) == []  # 76%


def test_weight_turning_and_routes():
    assert check.check_truck({**PROBLEM, "limit": 79}, truck(GOOD)) == ["C1: too heavy"]
    fallen = truck(GOOD)
    fallen["boxes"][0]["h"] = 400
    assert check.check_truck(PROBLEM, fallen)[0].startswith("C3")
    assert check.check_truck(PROBLEM, truck(GOOD, route=(1, 2, 1)))[0].startswith("F1")
    # Visiting 2 first makes customer 1's boxes block the door.
    assert all(e.startswith("C2") for e in check.check_truck(PROBLEM, truck(GOOD, route=(2, 1))))
    assert check.check_truck(PROBLEM, truck(GOOD, route=(2, 1)))


def test_whole_answers():
    problem = check.read_problem(TINY)
    answer = solve(parse_published(TINY, "tiny"), "savings")
    assert check.check_answer(problem, answer)["errors"] == []
    short = copy.deepcopy(answer)
    gone = short["routes"][0]["boxes"].pop()["box_id"]
    short["routes"][0]["stops"] = [{**s, "boxes": [b for b in s["boxes"] if b != gone]} for s in short["routes"][0]["stops"]]
    assert any("missing" in e for e in check.check_answer(problem, short)["errors"])
    assert any("we said" in e for e in check.check_answer(problem, {**answer, "total_distance": 1.0})["errors"])
