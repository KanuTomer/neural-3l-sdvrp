"""Stage 4: the one function the app and the API call to solve a problem."""

import copy
import json
from concurrent.futures import ThreadPoolExecutor

import pytest

from routing3l.instances import CONTAINER, Instance, generate_instance
from routing3l.packer import validate_placements
from routing3l.solution import evaluate_solution
from routing3l.solve import METHODS, check_problem, choose_network, sample_problem, solve


def small(customers=6, orders="large", seed=5_400_000):
    return generate_instance(customers, seed, orders=orders)


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("method", METHODS)
def test_every_answer_delivers_every_box_once_inside_its_truck(method, split):
    data = small(10)
    answer = solve(data, method, split, gens=5)
    json.dumps(answer)  # the API sends it as JSON
    stops = [[(s["customer"], tuple(s["boxes"])) for s in r["stops"]] for r in answer["routes"]]
    again = evaluate_solution(Instance(data), stops, allow_split=split)
    assert again["total_distance"] == pytest.approx(answer["total_distance"])
    assert (again["infeasible_routes"], again["trucks"]) == (0, answer["trucks"])
    sizes = {b["box_id"]: sorted((b["length"], b["width"], b["height"])) for b in data["boxes"]}
    placed = [b for r in answer["routes"] for b in r["boxes"]]
    assert sorted(b["box_id"] for b in placed) == sorted(sizes)
    for r in answer["routes"]:
        assert not validate_placements(r["boxes"], CONTAINER)
        assert {(b["box_id"], b["customer"]) for b in r["boxes"]} == {(b, s["customer"]) for s in r["stops"] for b in s["boxes"]}
    assert all(sorted((b["l"], b["w"], b["h"])) == sizes[b["box_id"]] for b in placed)
    part_orders = {s["customer"] for r in answer["routes"] for s in r["stops"] if not s["whole_order"]}
    assert len(part_orders) == answer["split_customers"]
    assert split or not part_orders


def test_sample_problems_have_the_depot_near_the_middle():
    seeds = []
    for number in (0, 1, 2, 500, 99_999):
        problem = sample_problem("R20", number)
        depot = problem["customers"][0]
        assert 300 <= depot["x"] <= 700 and 300 <= depot["y"] <= 700
        assert problem == {**generate_instance(20, problem["seed"]), "name": f"R20 #{number}"}
        seeds.append(problem["seed"])
    assert seeds == sorted(set(seeds)) and 3_000_000 <= seeds[0] and seeds[-1] < 5_000_000  # clear of the unit tests


def test_the_network_fits_the_problem():
    for kind, names in {"R20": ("route_R20", "route_R20"), "R50": ("route_R50", "route_R50"),
                        "L20": ("route_L20_split_1h", "route_L20_whole_1h")}.items():
        for number in range(5):
            inst = Instance(sample_problem(kind, number))
            assert [choose_network(inst, split) for split in (True, False)] == [(name, []) for name in names]
    assert "20 customers, not 8" in choose_network(Instance(small(8)), True)[1][0]


def test_requests_at_the_same_time_get_the_usual_answers():
    problems = [sample_problem(kind, number) for kind in ("L20", "R20") for number in range(4)]
    usual = [solve(p, "network")["routes"] for p in problems]
    with ThreadPoolExecutor(8) as pool:
        assert list(pool.map(lambda p: solve(p, "network")["routes"], problems)) == usual


@pytest.mark.parametrize("customers", [2, 3])
@pytest.mark.parametrize("method", METHODS)
def test_very_small_problems(method, customers):
    assert solve(check_problem(small(customers)), method, gens=3)["trucks"] >= 1


def test_check_problem_keeps_a_good_problem():
    data = small()
    clean = check_problem(json.loads(json.dumps({**data, "extra": "left out"})))
    assert "extra" not in clean
    assert all(clean[k] == data[k] for k in ("name", "container", "customers", "boxes"))


def change(path, value):
    def apply(data):
        at = data
        for key in path[:-1]:
            at = at[key]
        at[path[-1]] = value
    return apply


@pytest.mark.parametrize("bad, message", [
    (change(["customers"], "x"), 'needs "customers"'),
    (change(["boxes"], None), 'needs "boxes"'),
    (change(["customers"], [{}]), "2 to 50 customers"),
    (change(["container", "L"], 5000.0), "Only one truck size"),
    (change(["boxes", 1, "box_id"], "c1_b0"), "listed twice"),
    (change(["boxes", 0, "length"], float("nan")), "length of box"),
    (change(["boxes", 0, "width"], -5), "width of box"),
    (change(["boxes", 0, "height"], 10 ** 400), "height of box"),
    (change(["boxes", 0, "height"], True), "height of box"),
    (change(["boxes", 0], 7), "Every box needs"),
    (change(["customers", 2, "customer_id"], 9), "must have customer_id 2"),
    (change(["customers", 2], None), "Customer 2 needs"),
    (change(["customers", 0], None), "The depot"),
    (change(["customers", 0, "assigned_boxes"], ["c1_b0"]), "can't have boxes"),
    (change(["customers", 2, "assigned_boxes"], []), "1 to 30 boxes"),
    (change(["customers", 2, "assigned_boxes"], ["c1_b0"]), "already in another order"),
    (change(["customers", 2, "assigned_boxes"], [["c2_b0"]]), "doesn't exist"),
    (change(["customers", 2, "x"], 1001), "Customer 2: x"),
    (lambda d: d["customers"][1]["assigned_boxes"].pop(), "belongs to no customer"),
    (lambda d: [b.update(length=2000, width=1000, height=1000) for b in d["boxes"]], "can't load this order"),
])
def test_check_problem_says_what_is_wrong(bad, message):
    data = copy.deepcopy(small())
    bad(data)
    with pytest.raises(ValueError, match=message):
        check_problem(data)


@pytest.mark.parametrize("data", [None, [], "x", {}])
def test_check_problem_refuses_anything_else(data):
    with pytest.raises(ValueError):
        check_problem(data)


def test_bad_choices_are_refused():
    for wrong in (lambda: sample_problem("X", 1), lambda: sample_problem("R20", -1), lambda: solve(small(), "x"),
                  lambda: solve(small(), "proposed", gens=0), lambda: solve(small(), "proposed", gens=1001)):
        with pytest.raises(ValueError):
            wrong()
