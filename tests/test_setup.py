"""Small, fast checks for the setup stage."""

import random

import pytest

from routing3l import packer
from routing3l.ga_baseline_c import GAConfig, PackingDecoder, order_crossover, run_ga
from routing3l.instances import CONTAINER, Instance, generate_instance
from routing3l.solution import evaluate_solution, route_boxes


def test_same_seed_same_instance():
    assert generate_instance(20, 7) == generate_instance(20, 7)
    assert generate_instance(20, 7) != generate_instance(20, 8)


def test_every_customer_fits_an_empty_truck():
    inst = Instance(generate_instance(30, 3))
    for cid in inst.customer_ids:
        assert packer.pack_best_of_4(inst.container, inst.boxes[cid])["feasible"]


def test_packings_never_overlap_or_leave_the_truck():
    inst = Instance(generate_instance(40, 5))
    rng = random.Random(0)
    for _ in range(20):
        route = rng.sample(inst.customer_ids, rng.randint(1, 25))
        result = packer.pack_best_of_4(inst.container, route_boxes(inst, route))
        packer.check_packing(inst.container, result)  # raises on any overlap / out of bounds


def test_check_packing_rejects_overlap():
    bad = {"placements": [
        {"box_id": "a", "x": 0, "y": 0, "z": 0, "l": 100, "w": 100, "h": 100},
        {"box_id": "b", "x": 50, "y": 50, "z": 50, "l": 100, "w": 100, "h": 100},
    ]}
    with pytest.raises(ValueError):
        packer.check_packing(CONTAINER, bad)


def test_loading_binds():
    """With the 2.3x boxes, 20 customers should not all fit in one truck."""
    inst = Instance(generate_instance(20, 11))
    assert not PackingDecoder(inst).fits(inst.customer_ids)


def test_order_crossover_gives_a_permutation():
    rng = random.Random(1)
    a, b = list(range(10)), rng.sample(range(10), 10)
    for _ in range(50):
        assert sorted(order_crossover(rng, a, b)) == a


def test_decoder_serves_everyone_once_with_feasible_routes():
    inst = Instance(generate_instance(25, 2))
    routes = PackingDecoder(inst).decode(random.Random(4).sample(inst.customer_ids, 25))
    result = evaluate_solution(inst, routes)
    assert result["infeasible_routes"] == 0
    assert result["trucks"] >= 2


def test_evaluate_rejects_missing_customer():
    inst = Instance(generate_instance(5, 1))
    with pytest.raises(ValueError):
        evaluate_solution(inst, [inst.customer_ids[:-1]])


def test_tiny_ga_run_is_reproducible():
    data = generate_instance(12, 9)
    cfg = GAConfig(pop_size=10, gens=5, seed=3)
    first, second = run_ga(data, cfg), run_ga(data, cfg)
    assert first["routes"] == second["routes"]
    assert first["infeasible_routes"] == 0
    assert first["history"] == sorted(first["history"], reverse=True)  # best score never gets worse
