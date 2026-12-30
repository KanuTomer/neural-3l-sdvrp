import random
import time

import pytest

from routing3l.ga_baseline_c import GAConfig, PackingDecoder
from routing3l.ga_proposed import PackerLimit, run_proposed
from routing3l.heuristics import savings, two_opt
from routing3l.instances import Instance, generate_instance, make_realistic
from routing3l.solution import direct_trips, evaluate_solution
from routing3l.split import SplitDecoder, WholeDecoder, split_move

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
    some = run_proposed(data, GAConfig(pop_size=40, gens=100_000, seed=1), SplitDecoder, deadline=start + 0.5)
    assert some["infeasible_routes"] == 0 and 1 <= len(some["history"]) < 100_000
    assert time.perf_counter() - start < 5
    far = run_proposed(data, GAConfig(pop_size=20, gens=5, seed=1), deadline=time.perf_counter() + 1000)
    assert far["routes"] == run_proposed(data, GAConfig(pop_size=20, gens=5, seed=1))["routes"]


def _with_rules(seed):
    return direct_trips(Instance(make_realistic(generate_instance(12, seed, orders="large"))))[1]


def _cleaned_savings(data):
    inst = Instance(data)
    return two_opt(inst, split_move(SplitDecoder(inst), two_opt(inst, savings(inst))))


def test_the_plain_score_is_only_the_goal():
    cfg = GAConfig(pop_size=20, gens=3, seed=1)
    data = generate_instance(12, SEED + 4)
    r = run_proposed(data, cfg, plain=True)
    assert r["best_score"] == pytest.approx(r["total_distance"])
    r = run_proposed(_with_rules(SEED + 4), cfg, SplitDecoder, plain=True)
    assert r["best_score"] == pytest.approx(1_000_000 * r["trucks"] + r["total_distance"])


def test_with_trucks_first_the_cut_with_fewer_trucks_wins():
    different = 0
    for seed in range(6):
        inst = Instance(_with_rules(SEED + 10 + seed))
        decoder = SplitDecoder(inst)
        cuts = [decoder.decode_whole(inst.customer_ids), decoder.decode_split(inst.customer_ids)]
        shorter = decoder.decode(inst.customer_ids)
        decoder.trucks_first = True
        fewer = decoder.decode(inst.customer_ids)
        assert decoder.distance(shorter) == min(map(decoder.distance, cuts)) and len(fewer) == min(map(len, cuts))
        different += shorter != fewer
    assert different  # otherwise the option was never needed here


def test_a_seed_keeps_its_own_trucks():
    lost = 0
    for seed in range(4):
        data = _with_rules(SEED + 20 + seed)
        inst, plan = Instance(data), _cleaned_savings(data)
        start = evaluate_solution(inst, plan, allow_split=True)
        order = list(dict.fromkeys(s if isinstance(s, int) else s[0] for r in plan for s in r))
        again = SplitDecoder(inst).decode(order)
        lost += (len(again), SplitDecoder(inst).distance(again)) > (start["trucks"], start["total_distance"] + 1e-6)
        for deadline in (None, time.perf_counter() - 1):  # also when there is only time to score one ordering
            r = run_proposed(data, GAConfig(pop_size=10, gens=2, seed=1), SplitDecoder, deadline, plain=True, seeds=[plan])
            assert r["infeasible_routes"] == 0
            assert (r["trucks"], r["total_distance"]) <= (start["trucks"], start["total_distance"] + 1e-6)
    assert lost  # cutting the ordering again would have lost something, so remembering the trucks matters


def test_patience_stops_a_search_that_no_longer_improves():
    data = generate_instance(8, SEED + 6)
    history = run_proposed(data, GAConfig(pop_size=20, gens=100_000, seed=1), patience=10)["history"]
    assert len(history) < 100_000 and history[-1] == history[-11]
    assert len(history) == 11 or history[-12] > history[-1]  # it stopped as soon as it could


def test_bad_seeds_are_refused_or_lose():
    data = generate_instance(12, SEED + 5, orders="large")
    ids, cfg = Instance(data).customer_ids, GAConfig(pop_size=6, gens=1, seed=1)
    r = run_proposed(data, cfg, WholeDecoder, plain=True, seeds=[[ids]])  # everything on one truck
    assert r["infeasible_routes"] == 0 and r["trucks"] > 1
    with pytest.raises(ValueError, match="population"):
        run_proposed(data, cfg, seeds=[[[c] for c in ids]] * 7)
