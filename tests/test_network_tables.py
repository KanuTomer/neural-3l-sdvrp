"""Stage 5d, M1: the network works on any truck size and on distance tables.

Generated problems must go through exactly the old code path (the 1,200-answer recheck covers the numbers).
"""

import copy
from functools import partial

import numpy as np
import pytest
import torch

from routing3l.compiled_check import CompiledCheck
from routing3l.instances import Instance, generate_instance
from routing3l.published import parse_published
from routing3l.route_model import RouteNet, build_routes
from routing3l.simulator import InstanceBatch, MLPCheck
from routing3l.solution import route_distance
from scripts.train_route_model import make_problem
from tests.test_published import TINY


def test_generated_problems_keep_straight_lines():
    batch = InstanceBatch([generate_instance(6, 5_000_301)])
    assert batch.dist is None


def test_box_features_follow_the_problems_own_truck():
    # Doubling the truck and every box changes nothing the network sees.
    data = generate_instance(6, 5_000_302, orders="large")
    big = copy.deepcopy(data)
    big["container"] = {k: 2 * v for k, v in big["container"].items()}
    for b in big["boxes"]:
        for k in ("length", "width", "height"):
            b[k] = round(b[k]) * 2  # the batch rounds sizes to mm; keep the doubling exact
    for b in data["boxes"]:
        for k in ("length", "width", "height"):
            b[k] = round(b[k])
    small, large = InstanceBatch([data]), InstanceBatch([big])
    assert torch.allclose(small.totals, large.totals, atol=1e-6)
    small.add_split_data(), large.add_split_data()
    assert torch.allclose(small.box_totals, large.box_totals, atol=1e-6)


def test_table_distances_drive_the_simulator():
    data = parse_published(TINY, "tiny")
    inst = Instance(data)
    batch = InstanceBatch([data])
    scale = batch.dist[0, 0, 1].item() / data["distances"][0][1]
    assert batch.dist[0].numpy() == pytest.approx(np.array(data["distances"]) * scale)
    assert batch.xy.min().item() == pytest.approx(0, abs=1e-4) and batch.xy.max().item() == pytest.approx(1000, abs=1e-2)
    torch.manual_seed(0)
    sim, _ = build_routes(RouteNet(), batch, CompiledCheck(), MLPCheck("results/fit_mlp.npz"), greedy=True)
    for k, routes in enumerate(sim.routes()[0]):
        expected = sum(route_distance(inst, r) for r in routes) * scale
        assert sim.distance[0, k].item() == pytest.approx(expected)


def test_mixed_orders_are_repeatable_and_shaped_like_the_published_ones():
    from routing3l.instances import CONTAINER, MIXED_ORDER, MIXED_SIZES

    a, b = generate_instance(30, 5_000_500, orders="mixed"), generate_instance(30, 5_000_500, orders="mixed")
    assert a == b and a["name"] == "M30_s5000500"
    assert generate_instance(30, 5_000_501, orders="mixed") != a
    truck = CONTAINER["L"] * CONTAINER["W"] * CONTAINER["H"]
    inst = Instance(a)
    for own in inst.boxes.values():
        sizes = {(x["length"], x["width"], x["height"]) for x in own}
        assert MIXED_SIZES[0] <= len(sizes) <= MIXED_SIZES[1]
        share = sum(x["length"] * x["width"] * x["height"] for x in own) / truck
        last = min(x["length"] * x["width"] * x["height"] for x in own) / truck
        assert share - max(s[0] * s[1] * s[2] for s in sizes) / truck < MIXED_ORDER[1]  # stops once the order is filled
        assert last > 0


def test_old_order_kinds_are_unchanged():
    # The mixed kind must not touch the random draws of the others.
    d = generate_instance(5, 1_100_000, orders="large")
    assert d["name"] == "L5_s1100000" and "orders" not in d


def test_the_trucks_goal_puts_trucks_first():
    from routing3l.route_model import plan_cost, round_trips

    data = [generate_instance(12, 5_000_600 + i, orders="large") for i in range(3)]
    batch = InstanceBatch(data)
    torch.manual_seed(1)
    sim, _ = build_routes(RouteNet(), batch, CompiledCheck(), MLPCheck("results/fit_mlp.npz"), greedy=False)
    assert torch.equal(plan_cost(sim, "distance"), sim.distance)
    assert (sim.distance / round_trips(batch)[:, None] < 1).all()
    cost = plan_cost(sim, "trucks")
    for b in range(batch.B):
        pairs = [(int(sim.trucks[b, k]), float(sim.distance[b, k])) for k in range(batch.N)]
        assert sorted(range(batch.N), key=lambda k: pairs[k]) == sorted(range(batch.N), key=lambda k: float(cost[b, k]))
    share = sim.distance / round_trips(batch)[:, None]
    assert torch.allclose(plan_cost(sim, "trucks", 10), sim.trucks + 10 * share)
    with pytest.raises(ValueError):
        plan_cost(sim, "fuel")


def test_the_box_cap_draws_too_big_problems_again():
    make = partial(make_problem, customers=10, orders="mixed", rules=False)
    seeds = range(5_000_400, 5_000_412)
    free, capped = [make(s) for s in seeds], [make(s, max_boxes=60) for s in seeds]
    sizes = [len(p["boxes"]) for p in free]
    assert min(sizes) <= 60 < max(sizes)  # so the cap changes some problems, but not all
    assert all(len(p["boxes"]) <= 60 for p in capped)
    assert all(p == q for p, q, n in zip(free, capped, sizes) if n <= 60)
    assert len({p["seed"] for p in capped}) == len(capped)


def test_solve_keeps_the_networks_plan_with_the_fewest_trucks_when_trucks_come_first():
    from routing3l.solve import _network

    fewer = 0
    for i in range(4):
        data = make_problem(5_000_700 + i, customers=20, orders="normal", rules=True)
        assert data["goal"] == "trucks_then_distance"
        inst = Instance(data)
        by_trucks, by_distance = (_network({**data, "goal": goal}, "route_R20", "cpu") for goal in (data["goal"], "distance"))
        length = [sum(route_distance(inst, r) for r in plan) for plan in (by_trucks, by_distance)]
        assert len(by_trucks) <= len(by_distance) and length[0] >= length[1] - 1e-6
        fewer += len(by_trucks) < len(by_distance)
    assert fewer  # the two goals really choose different plans here


def test_trucks_first_with_splitting_uses_the_network_that_can_split():
    from routing3l.solve import choose_network

    plain = generate_instance(20, 5_000_710)
    trucks_first = Instance({**plain, "goal": "trucks_then_distance"})
    assert choose_network(Instance(plain), split=True)[0] == "route_R20"
    assert choose_network(trucks_first, split=True)[0] == "route_L20_split_1h"
    assert choose_network(trucks_first, split=False)[0] == "route_R20"  # whole orders: as before
