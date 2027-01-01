"""Stage 4: the one function the app and the API call to solve a problem."""

import copy
import json
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import pytest

from routing3l.instances import CONTAINER, Instance, generate_instance, make_realistic
from routing3l.packer import GENDREAU, validate_placements, validate_rules
from routing3l.solution import evaluate_solution
from routing3l.solve import METHODS, _Search, check_problem, choose_network, sample_problem, solve


def small(customers=6, orders="large", seed=5_400_000):
    return generate_instance(customers, seed, orders=orders)


@pytest.mark.parametrize("search", [None, 0.5])
@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("method", METHODS)
def test_every_answer_delivers_every_box_once_inside_its_truck(method, split, search):
    data = small(10)
    answer = solve(data, method, split, gens=5, search=search)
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


@pytest.mark.parametrize("rules", [False, True])
@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("method", ["network", "savings"])
def test_a_search_is_never_worse_than_one_plan_and_keeps_to_its_time(method, split, rules):
    better, search = 0, 3.0 if rules else 1.0  # with the rules, cleaning up one plan can take most of a second
    for seed in range(3):
        data = generate_instance(15, 5_410_000 + seed, orders="large")
        data = make_realistic(data) if rules else data  # with the rules the goal is trucks first
        one, many = solve(data, method, split), solve(data, method, split, search=search)
        assert many["seconds"] < search + 3
        key = ("trucks", "total_distance") if rules else ("total_distance",)
        one, many = ([a[k] for k in key] for a in (one, many))
        assert many[:-1] < one[:-1] or (many[:-1] == one[:-1] and many[-1] <= one[-1] + 1e-6)
        better += many != pytest.approx(one)
    assert better  # and on most problems it does find something better


def test_the_ga_uses_the_search_time_and_not_the_generations():
    solve(small(), "proposed", gens=1)  # compile first
    answer = solve(small(15), "proposed", gens=1, search=1.0)
    assert answer["gens"] > 1 and 0.7 < answer["seconds"] < 4


def test_searches_at_the_same_time_take_turns():
    solve(small(), "proposed", gens=1)  # compile first
    start = time.perf_counter()
    with ThreadPoolExecutor(3) as pool:
        answers = list(pool.map(lambda m: solve(small(15), m, search=1.0), METHODS))
    assert all(a["seconds"] < 2 for a in answers)  # each has its own second to itself
    assert time.perf_counter() - start > 2.5


@pytest.mark.parametrize("method", ["network", "savings"])
def test_later_rounds_bring_new_plans_and_the_same_ones_for_the_same_seed(method):
    def rounds(seed):
        many = _Search(small(12), True, seed, time.perf_counter(), 1000)
        source = many.network("route_L20_split_1h", "cpu") if method == "network" else many.savings()
        return [next(source) for _ in range(3)]

    first, again, other = rounds(1), rounds(1), rounds(2)
    assert first == again and first[0] == other[0] and first[1:] != other[1:]
    assert first[1] != first[2]


@pytest.mark.parametrize("method", METHODS)
def test_a_small_problem_stops_when_it_has_no_new_plans(method):
    start = time.perf_counter()
    assert solve(check_problem(small(2)), method, search=60)["trucks"] >= 1
    assert time.perf_counter() - start < 30


@pytest.mark.parametrize("wrong", [{"search": 0}, {"search": -1}, {"search": float("nan")}, {"search": float("inf")},
                                   {"search": 1, "limit": 1}])
def test_bad_search_times_are_refused(wrong):
    with pytest.raises(ValueError, match="search time"):
        solve(small(), "savings", **wrong)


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


def test_sample_problems_with_rules_are_the_same_problems_with_weights_and_fragile_boxes():
    for kind in ("L20", "R20", "R50"):
        plain, ruled = sample_problem(kind, 4), sample_problem(kind, 4, rules=True)
        assert ruled == make_realistic(plain) and ruled["customers"] == plain["customers"]
        assert [{k: b[k] for k in plain["boxes"][0]} for b in ruled["boxes"]] == plain["boxes"]
        assert Instance(ruled).rules == GENDREAU and ruled["goal"] == "trucks_then_distance"
        assert "rules" not in plain and "weight" not in plain["boxes"][0]


def test_a_downloaded_problem_with_rules_can_be_checked_with_and_without_them():
    data = json.loads(json.dumps(sample_problem("L20", 4, rules=True)))
    with_rules, without = check_problem(data, rules=True), check_problem(data)
    assert with_rules["notes"] == []
    assert all(with_rules[k] == data[k] for k in ("name", "container", "customers", "boxes", "rules", "goal"))
    assert without.pop("notes") == ["This problem comes with loading rules, but they were switched off."]
    assert without == check_problem(sample_problem("L20", 4))  # nothing else of the rules is left


def test_missing_weights_and_fragility_are_noted():
    data = small()
    data["boxes"][0] |= {"weight": 12, "fragile": True}
    clean, n = check_problem(data, rules=True), len(data["boxes"])
    assert clean["boxes"] == data["boxes"]
    assert [note.split(",")[0] for note in clean["notes"]] == [f'{n - 1} of {n} boxes have no "{k}"' for k in ("weight", "fragile")]
    assert check_problem(clean, rules=True) == clean  # so a download can be uploaded again


@pytest.mark.parametrize("bad, message", [
    (change(["container", "max_weight"], 9000), "Only one weight limit"),
    (change(["container", "L"], 5000.0), "Only one truck size"),
    (change(["container"], None), "Only one truck size"),
    (change(["boxes", 0, "weight"], -1), "weight of box"),
    (change(["boxes", 0, "weight"], 3501), "weight of box"),
    (change(["boxes", 0, "weight"], "5"), "weight of box"),
    (change(["boxes", 0, "fragile"], 1), "must be true or false"),
    (lambda d: d["boxes"][0].update(length=100, width=100, height=1900), "fits no empty truck under the loading rules"),
])
def test_check_problem_with_rules_says_what_is_wrong(bad, message):
    data = copy.deepcopy(small())
    bad(data)
    with pytest.raises(ValueError, match=message):
        check_problem(data, rules=True)


@pytest.mark.parametrize("customers, each, size, message", [
    (50, 11, 600, "at most 500 boxes"), (21, 10, 100, "more than 200 could share one truck"),
    (50, 10, 600, None), (20, 10, 100, None), (50, 30, 100, "at most 500 boxes")])
def test_with_rules_fewer_boxes_are_allowed(customers, each, size, message):
    ids = {c: [f"{c}_{k}" for k in range(each)] for c in range(1, customers + 1)}
    data = {"customers": [{"customer_id": c, "x": 1, "y": 1, "assigned_boxes": ids.get(c, [])} for c in range(customers + 1)],
            "boxes": [{"box_id": i, "length": size, "width": size, "height": size} for own in ids.values() for i in own]}
    with pytest.raises(ValueError, match=message) if message else nullcontext():
        check_problem(data, rules=True)
    if size == 100:
        check_problem(data)  # without the rules there is no such limit


@pytest.mark.parametrize("split", [True, False])
@pytest.mark.parametrize("method", METHODS)
def test_checked_problems_are_solved_by_the_rules_even_when_an_order_needs_two_trucks(method, split):
    data = small(5)
    heavy = data["customers"][1]["assigned_boxes"]
    for b in data["boxes"]:
        b |= {"weight": 5000 / len(heavy) if b["box_id"] in heavy else 20, "fragile": b["box_id"].endswith("0")}
    problem = check_problem(data, rules=True)
    answer = solve(problem, method, split, search=0.5)
    by_id, seen = {b["box_id"]: b for b in data["boxes"]}, []
    for truck in answer["routes"]:
        visit = {s["customer"]: i for i, s in enumerate(truck["stops"])}
        placed = [{**p, "stop": visit[p["customer"]]} for p in truck["boxes"]]
        assert not validate_rules(placed, problem["container"], GENDREAU, data["boxes"])
        assert sum(by_id[p["box_id"]]["weight"] for p in placed) <= 3500
        seen += [p["box_id"] for p in placed]
    assert sorted(seen) == sorted(by_id) and answer["direct_trips"] >= 1


@pytest.mark.parametrize("data", [None, [], "x", {}])
def test_check_problem_refuses_anything_else(data):
    with pytest.raises(ValueError):
        check_problem(data)


def test_bad_choices_are_refused():
    for wrong in (lambda: sample_problem("X", 1), lambda: sample_problem("R20", -1), lambda: solve(small(), "x"),
                  lambda: solve(small(), "proposed", gens=0), lambda: solve(small(), "proposed", gens=1001)):
        with pytest.raises(ValueError):
            wrong()
