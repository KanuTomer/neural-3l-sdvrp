import random
import time

from routing3l.ga_baseline_c import GAConfig, PackingDecoder
from routing3l.ga_proposed import PackerLimit, run_proposed
from routing3l.instances import Instance, generate_instance
from routing3l.split import SplitDecoder

SEED = 5_300_000


def test_packer_limit_only_makes_trucks_that_fit():
    inst = Instance(generate_instance(30, SEED))
    decoder = PackingDecoder(inst)
    limit = PackerLimit(inst, decoder)
    order = random.Random(0).sample(inst.customer_ids, 30)
    full = limit.cut(order, 0)
    assert full == decoder.decode(order) == limit.cut(order, 5) == limit.cut(order, 8, 0.14)
    for options in ({"offset": -5}, {"offset": 0, "max_distance": 1500.0}, {"offset": -5, "max_distance": 1500.0}):
        routes = limit.cut(order, **options)
        assert [c for r in routes for c in r] == order
        assert all(decoder.fits(r) for r in routes)
        assert len(routes) >= len(full)


def test_five_fewer_boxes_leaves_room():
    inst = Instance(generate_instance(30, SEED + 1))
    limit = PackerLimit(inst, PackingDecoder(inst))
    order = inst.customer_ids
    first_full, first_emptier = limit.cut(order, 0)[0], limit.cut(order, -5)[0]
    assert limit.boxes(first_emptier) <= limit.boxes(first_full) - 5


def test_run_is_valid_and_repeatable():
    data = generate_instance(20, SEED + 2)
    cfg = GAConfig(pop_size=20, gens=5, seed=1)
    a, b = run_proposed(data, cfg), run_proposed(data, cfg)
    assert a["routes"] == b["routes"] and a["best_score"] == b["best_score"]
    assert a["infeasible_routes"] == 0  # evaluate_solution also raises if a customer is missed or repeated
    assert all(x >= y for x, y in zip(a["history"], a["history"][1:]))


def test_a_deadline_stops_it_inside_a_generation_with_a_valid_answer():
    data = generate_instance(20, SEED + 3)
    cfg = GAConfig(pop_size=40, gens=200, seed=1)
    passed = run_proposed(data, cfg, deadline=time.perf_counter() - 1)  # one ordering is scored, nothing more
    assert passed["trucks"] and passed["infeasible_routes"] == 0 and len(passed["history"]) == 1
    start = time.perf_counter()
    some = run_proposed(data, cfg, SplitDecoder, deadline=start + 0.5)
    assert some["infeasible_routes"] == 0 and 1 <= len(some["history"]) < 200
    assert time.perf_counter() - start < 5
    far = run_proposed(data, GAConfig(pop_size=20, gens=5, seed=1), deadline=time.perf_counter() + 1000)
    assert far["routes"] == run_proposed(data, GAConfig(pop_size=20, gens=5, seed=1))["routes"]
