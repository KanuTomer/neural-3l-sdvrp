"""Stage 5: the loading rules (C1-C5) in the reference packer and the independent checker."""

import random

import pytest

from routing3l.packer import GENDREAU, Rules, pack_best_of_4, pack_route, validate_placements, validate_rules

TRUCK = {"L": 1000.0, "W": 500.0, "H": 500.0}


def box(i, l, w, h, weight=0.0, fragile=False):
    return {"box_id": f"b{i}", "length": l, "width": w, "height": h, "weight": weight, "fragile": fragile}


def spot(b, x, y, z, stop, l=None, w=None, h=None):
    return {"box_id": b["box_id"], "x": x, "y": y, "z": z, "stop": stop,
            "l": l or b["length"], "w": w or b["width"], "h": h or b["height"]}


def test_without_rules_nothing_changes():
    rng = random.Random(1)
    stops = [[box(f"{s}{k}", rng.uniform(50, 400), rng.uniform(50, 300), rng.uniform(50, 300)) for k in range(4)]
             for s in range(3)]
    assert pack_route(TRUCK, stops, None) == pack_best_of_4(TRUCK, [b for s in stops for b in s])


def test_the_checker_finds_each_broken_rule():
    a, b = box(1, 400, 500, 200), box(2, 400, 500, 200, fragile=True)
    # Stop 1's box sits between stop 0's box and the door (higher x, same height band).
    assert "blocks" in " ".join(validate_rules([spot(a, 0, 0, 0, 0), spot(b, 500, 0, 0, 1)], TRUCK, GENDREAU, [a, b]))
    # ... and on top of it.
    assert "blocks" in " ".join(validate_rules([spot(a, 0, 0, 0, 0), spot(b, 0, 0, 200, 1)], TRUCK, GENDREAU, [a, b]))
    # A non-fragile box on a fragile one.
    assert "fragile" in " ".join(validate_rules([spot(b, 0, 0, 0, 1), spot(a, 0, 0, 200, 0)], TRUCK, GENDREAU, [a, b]))
    # Floating: half its base over nothing.
    c = box(3, 400, 250, 100)
    assert "supported on 50%" in " ".join(
        validate_rules([spot(c, 0, 0, 0, 0), spot(a, 0, 0, 100, 0)], TRUCK, GENDREAU, [a, c]))
    # Tipped on its side.
    assert "not upright" in " ".join(validate_rules([spot(a, 0, 0, 0, 0, l=200, w=500, h=400)], TRUCK, GENDREAU, [a]))
    # Too heavy.
    heavy = box(4, 100, 100, 100, weight=900)
    assert "weighs" in " ".join(validate_rules([spot(heavy, 0, 0, 0, 0)], {**TRUCK, "max_weight": 500}, GENDREAU, [heavy]))
    # A good load passes: stop 1 (visited later) deepest, stop 0 nearest the door.
    assert validate_rules([spot(a, 600, 0, 0, 0), spot(b, 0, 0, 0, 1)], TRUCK, GENDREAU, [a, b]) == []


def test_upright_boxes_cannot_be_tipped_to_fit():
    tall = [[box(1, 300, 300, 600)]]  # fits only lying down: the truck is 500 high
    assert pack_route(TRUCK, tall, Rules(upright=False))["feasible"]
    assert not pack_route(TRUCK, tall, GENDREAU)["feasible"]


def test_nothing_heavy_stands_on_a_fragile_box():
    # Each box covers the whole floor. The last stop's fragile box is loaded first, so the other box would have
    # to stand on it.
    stops = [[box(2, 1000, 500, 250)], [box(1, 1000, 500, 250, fragile=True)]]
    assert pack_route(TRUCK, stops, Rules(fragility=False))["feasible"]
    assert not pack_route(TRUCK, stops, GENDREAU)["feasible"]
    assert pack_route(TRUCK, [[box(3, 1000, 500, 250, fragile=True)], stops[1]], GENDREAU)["feasible"]
    assert pack_route(TRUCK, stops[::-1], GENDREAU)["feasible"]  # the fragile box on top is fine


def test_the_weight_limit():
    stops = [[box(1, 100, 100, 100, weight=300)], [box(2, 100, 100, 100, weight=300)]]
    assert pack_route({**TRUCK, "max_weight": 700}, stops, GENDREAU)["feasible"]
    assert not pack_route({**TRUCK, "max_weight": 500}, stops, GENDREAU)["feasible"]
    assert pack_route({**TRUCK, "max_weight": 500}, stops, Rules(weight=False))["feasible"]


def test_the_last_stop_is_loaded_deepest():
    stops = [[box(1, 400, 500, 500)], [box(2, 400, 500, 500)]]
    placed = {p["box_id"]: p for p in pack_route(TRUCK, stops, GENDREAU)["placements"]}
    assert placed["b2"]["x"] == 0 and placed["b1"]["x"] == 400  # the first stop's box sits by the door


VARIANTS = [GENDREAU, Rules(upright=False), Rules(lifo=False), Rules(fragility=False), Rules(weight=False),
            Rules(packer="guillotine"), Rules(packer="guillotine", upright=False)]


def random_route(rng, most_stops=5, most_boxes=8):
    return [[box(f"{s}_{k}", rng.uniform(40, 450), rng.uniform(40, 300), rng.uniform(40, 250),
                 weight=rng.uniform(1, 50), fragile=rng.random() < 0.2)
             for k in range(rng.randint(1, most_boxes))] for s in range(rng.randint(1, most_stops))]


@pytest.mark.parametrize("seed", range(60))
def test_the_compiled_packer_places_every_box_the_same_way(seed):
    from routing3l.compiled_packer import fits_route, pack_route_compiled
    rng = random.Random(1000 + seed)
    stops = random_route(rng)
    truck = {**TRUCK, "max_weight": 1000.0}
    for rules in VARIANTS:
        reference = pack_route(truck, stops, rules)
        compiled = pack_route_compiled(truck, stops, rules)
        assert reference["feasible"] == (compiled is not None) == fits_route(truck, stops, rules)
        if compiled is not None:
            rows = [[p[k] for k in ("x", "y", "z", "l", "w", "h", "stop")] for p in reference["placements"]]
            assert compiled.tolist() == rows
    assert fits_route(truck, stops, None) == pack_best_of_4(truck, [b for s in stops for b in s])["feasible"]


@pytest.mark.parametrize("seed", range(40))
def test_every_accepted_load_obeys_every_rule(seed):
    rng = random.Random(seed)
    stops = [[box(f"{s}_{k}", rng.uniform(40, 450), rng.uniform(40, 300), rng.uniform(40, 250),
                  weight=rng.uniform(1, 50), fragile=rng.random() < 0.2)
              for k in range(rng.randint(1, 8))] for s in range(rng.randint(1, 5))]
    truck = {**TRUCK, "max_weight": 1000.0}
    result = pack_route(truck, stops, GENDREAU)
    if result["feasible"]:
        boxes = [b for s in stops for b in s]
        assert len(result["placements"]) == len(boxes)
        assert validate_placements(result["placements"], truck) == []
        assert validate_rules(result["placements"], truck, GENDREAU, boxes) == []


def test_orders_too_big_for_one_truck_go_out_in_full_trucks_first():
    from routing3l.instances import Instance, generate_instance, make_realistic
    from routing3l.solution import direct_trips, evaluate_solution, loads, with_trips
    from routing3l.solve import solve
    data = make_realistic(generate_instance(20, 5_300_500, orders="large"))
    inst = Instance(data)
    trips, rest = direct_trips(inst)
    left = Instance(rest)
    assert trips and all(loads(inst, trip) for trip in trips)
    assert all(loads(left, [c]) for c in left.customer_ids)  # every rest fits one truck now
    assert len(rest["boxes"]) + sum(len(ids) for trip in trips for _, ids in trip) == len(data["boxes"])
    # The trips plus a route per remaining order deliver every box exactly once, under every rule.
    checked = evaluate_solution(inst, with_trips(trips, left, [[c] for c in left.customer_ids]), allow_split=True)
    assert checked["infeasible_routes"] == 0 and checked["trucks"] == len(trips) + 20
    answer = solve(data, "savings")
    assert answer["direct_trips"] == len(trips) and answer["trucks"] < checked["trucks"]
    # Without rules nothing changes.
    plain = generate_instance(20, 5_300_500, orders="large")
    assert direct_trips(Instance(plain)) == ([], plain)


def test_fragile_box_never_slides_under_a_sturdy_one():
    # Stage 5d: a fragile box was placed into a gap under a box that wasn't fragile. Found on a mixed
    # problem (dev seed 2,000,000, 10 customers, route [2, 10]); both packers must now refuse it.
    from routing3l.compiled_packer import pack_route_compiled
    from routing3l.instances import Instance, generate_instance, make_realistic
    from routing3l.solution import direct_trips, route_stops

    inst = Instance(direct_trips(Instance(make_realistic(generate_instance(10, 2_000_000, orders="mixed"))))[1])
    stops = route_stops(inst, [2, 10])
    boxes = [b for s in stops for b in s]
    res = pack_route(inst.container, stops, inst.rules)
    assert res is not None and res.get("feasible")
    assert validate_rules(res["placements"], inst.container, inst.rules, boxes) == []
    rows = [[p[k] for k in ("x", "y", "z", "l", "w", "h", "stop")] for p in res["placements"]]
    assert pack_route_compiled(inst.container, stops, inst.rules).tolist() == rows


@pytest.mark.parametrize("seed", range(6))
def test_the_compiled_packer_matches_on_many_identical_boxes(seed):
    # Stage 5d: the compiled packer remembers which spots are closed to a kind of box; the answers must not change.
    from routing3l.compiled_packer import pack_route_compiled
    from routing3l.instances import Instance, generate_instance, make_realistic
    from routing3l.solution import direct_trips, route_stops

    inst = Instance(direct_trips(Instance(make_realistic(generate_instance(12, 5_920_000 + seed, orders="mixed"))))[1])
    for route in ([1], [2, 3], [4, 5, 6], [12, 7, 9], [8, 10, 11, 1]):
        stops = route_stops(inst, route)
        res, fast = pack_route(inst.container, stops, inst.rules), pack_route_compiled(inst.container, stops, inst.rules)
        assert res["feasible"] == (fast is not None)
        if fast is not None:
            assert fast.tolist() == [[p[k] for k in ("x", "y", "z", "l", "w", "h", "stop")] for p in res["placements"]]
