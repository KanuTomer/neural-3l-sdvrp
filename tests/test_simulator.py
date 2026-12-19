"""The simulator must agree with the rest of the project: same distances, same trucks, same predictions."""

import random

import numpy as np
import pytest
import torch

from routing3l.ga_baseline_c import PackingDecoder
from routing3l.instances import Instance, generate_instance
from routing3l.predict_decoder import FitNetPredictor, MLPPredictor
from routing3l.simulator import FitNetCheck, InstanceBatch, MLPCheck, PackerCheck, RouteSimulator
from routing3l.solution import evaluate_solution, route_distance

DATA = [generate_instance(20, 5_000_000 + i) for i in range(4)]
K = 5


def run_orders(check, data=DATA, seed=0):
    """Serve each instance in K random orders, never going home by choice."""
    n = data[0]["num_customers"]
    rng = random.Random(seed)
    orders = [[rng.sample(range(1, n + 1), n) for _ in range(K)] for _ in data]
    sim = RouteSimulator(InstanceBatch(data), K, check)
    for step in range(n):
        action = torch.tensor([[o[step] for o in row] for row in orders])
        assert sim.allowed().gather(-1, action[..., None]).all()
        sim.step(action)
    assert sim.finished.all()
    return sim, orders


@pytest.mark.parametrize("make", [PackerCheck, MLPCheck, FitNetCheck])
def test_distance_trucks_and_customers_match_the_solution_checker(make):
    sim, _ = run_orders(make())
    for b, data in enumerate(DATA):
        for k, routes in enumerate(sim.routes()[b]):
            checked = evaluate_solution(Instance(data), routes)  # raises if anyone is missed or repeated
            assert sim.distance[b, k].item() == pytest.approx(checked["total_distance"], abs=1e-3)
            assert sim.trucks[b, k].item() == checked["trucks"]
            if make is PackerCheck:
                assert checked["infeasible_routes"] == 0


def test_with_the_packer_an_order_gives_baseline_c_trucks():
    sim, orders = run_orders(PackerCheck())
    for b, data in enumerate(DATA):
        decoder = PackingDecoder(Instance(data))
        assert sim.routes()[b] == [decoder.decode(o) for o in orders[b]]


@pytest.mark.parametrize("make, predictor", [(MLPCheck, MLPPredictor), (FitNetCheck, FitNetPredictor)])
def test_loading_checks_give_the_stage_1_probabilities(make, predictor):
    """Load one truck with everyone in order; compare P(fit) after each customer with the stage 1 code."""
    inst = Instance(DATA[0])
    n = len(inst.customer_ids)
    idx = np.arange(n)[None]
    pred = predictor(inst)
    want = pred.prob(idx, np.ones((1, n), dtype=bool))[0]
    inside = np.cumsum(pred.vol[idx[0]]) <= 0.80

    check = make()
    check.start(InstanceBatch(DATA[:1]), 1)
    stay, yes = torch.zeros((1, 1), dtype=torch.bool), torch.ones((1, 1), dtype=torch.bool)
    for c in range(1, n + 1):
        customer = torch.tensor([[c]])
        p = check.prob(customer) if make is MLPCheck else check.prob(customer, yes)
        assert p.item() == pytest.approx(want[c - 1] if inside[c - 1] else 0.0, abs=1e-4)
        check.load(customer, stay)


def test_going_home_early_starts_a_new_truck():
    inst = Instance(DATA[0])
    sim = RouteSimulator(InstanceBatch(DATA[:1]), 1, PackerCheck())
    assert not sim.allowed()[0, 0, 0]  # an empty truck can't go home
    plan = [[1], [2, 3]] + [[c] for c in range(4, 21)]
    for route in plan:
        for c in route:
            sim.step(torch.tensor([[c]]))
        assert sim.allowed()[0, 0, 0]
        sim.step(torch.tensor([[0]]))  # the last one does nothing: everyone is served
    assert sim.routes()[0][0] == plan
    assert sim.distance.item() == pytest.approx(sum(route_distance(inst, r) for r in plan), abs=1e-3)


def test_predictor_check_forgets_the_old_truck():
    """After going home, the next truck is judged on its own boxes only."""
    batch, home, yes = InstanceBatch(DATA[:1]), torch.ones((1, 1), dtype=torch.bool), torch.ones((1, 1), dtype=torch.bool)
    for make in (MLPCheck, FitNetCheck):
        used, fresh = make(), make()
        for check in (used, fresh):
            check.start(batch, 1)
        for c in range(1, 9):
            used.load(torch.tensor([[c]]), ~home)
        used.load(torch.tensor([[9]]), home)
        fresh.load(torch.tensor([[9]]), ~home)
        ask = (torch.tensor([[10]]),) if make is MLPCheck else (torch.tensor([[10]]), yes)
        assert used.prob(*ask).item() == pytest.approx(fresh.prob(*ask).item(), abs=1e-5)
