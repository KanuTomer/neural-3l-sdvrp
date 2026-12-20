"""Stage 3: the splitting simulator and the network that uses it."""

import random

import pytest
import torch

from routing3l.instances import Instance, generate_instance
from routing3l.route_model import RouteNet, build_routes
from routing3l.simulator import (
    InstanceBatch, MLPCheck, RouteSimulator, SplitMLPCheck, SplitPackerCheck, SplitSimulator, sum_totals)
from routing3l.solution import customer_of, evaluate_solution, route_boxes
from routing3l.split import SplitDecoder

DATA = [generate_instance(12, 5_300_400 + i, orders="large") for i in range(3)]


def random_rollouts(check, rollouts=4, seed=0):
    torch.manual_seed(seed)
    sim = SplitSimulator(InstanceBatch(DATA), rollouts, check)
    steps = 0
    while not sim.finished.all():
        p = sim.allowed().float()
        assert (p.sum(-1) > 0).all()  # there is always something to do
        sim.step(torch.multinomial(p.flatten(0, 1), 1).view(len(DATA), rollouts))
        steps += 1
        assert steps < 300
    return sim


def test_replaying_the_split_decoder_gives_the_same_boxes_on_every_truck():
    splits = 0
    for data in DATA:
        inst = Instance(data)
        decoder = SplitDecoder(inst)
        for seed in range(4):
            routes = decoder.decode_split(random.Random(seed).sample(inst.customer_ids, 12))
            sim = SplitSimulator(InstanceBatch([data]), 1, SplitPackerCheck())
            for route in routes:
                for stop in route:
                    sim.step(torch.tensor([[customer_of(stop)]]))
                sim.step(torch.tensor([[0]]))
            assert sim.routes()[0][0] == routes
            assert sim.distance.item() == pytest.approx(decoder.distance(routes), abs=1e-3)
            splits += sum(not isinstance(s, int) for r in routes for s in r)
    assert splits > 4


@pytest.mark.parametrize("make", [SplitPackerCheck, SplitMLPCheck])
def test_random_split_solutions_match_the_checker(make):
    sim, splits = random_rollouts(make()), 0
    for b, data in enumerate(DATA):
        for k, routes in enumerate(sim.routes()[b]):
            checked = evaluate_solution(Instance(data), routes, allow_split=True)  # raises if a box is lost or doubled
            assert checked["total_distance"] == pytest.approx(sim.distance[b, k].item(), abs=1e-3)
            assert checked["trucks"] == sim.trucks[b, k].item()
            if make is SplitPackerCheck:
                assert checked["infeasible_routes"] == 0
            splits += checked["split_customers"]
    assert splits > 10


def test_totals_of_waiting_boxes_and_load_stay_right():
    """Follow one rollout and recompute the running totals from scratch."""
    torch.manual_seed(1)
    batch = InstanceBatch(DATA[:1])
    sim = SplitSimulator(batch, 1, SplitMLPCheck())
    for _ in range(12):
        sim.step(torch.multinomial(sim.allowed()[0].float(), 1))
        assert torch.allclose(sim.left_totals[0, 0], sum_totals(batch.box_totals[0], sim.left[0, 0]), atol=1e-5)
        assert torch.allclose(sim.totals, sim.check.totals, atol=1e-5)
        inst = batch.instances[0]
        truck = sim.routes()[0][0][-1] if sim.load_count else []  # empty after going home
        volume = sum(b["length"] * b["width"] * b["height"] for b in route_boxes(inst, truck)) / (4000 * 1800 * 1800)
        assert sim.totals[0, 0, 0].item() == pytest.approx(volume, abs=1e-3)


@pytest.mark.parametrize("greedy", [True, False])
def test_the_network_can_split(greedy):
    torch.manual_seed(0)
    model = RouteNet(d_model=32, layers=2, heads=4, split=True)
    sim, logp = build_routes(model, InstanceBatch(DATA), SplitPackerCheck(), MLPCheck(), greedy)
    assert logp.shape == (3, 12) and torch.isfinite(logp).all()
    for b, data in enumerate(DATA):
        for k, routes in enumerate(sim.routes()[b]):
            assert evaluate_solution(Instance(data), routes, allow_split=True)["infeasible_routes"] == 0
            assert routes[0][0] == k + 1
    logp.sum().backward()
    assert model.pair[0].weight.grad[:, 5:].abs().sum() > 0  # the new inputs are used


def test_a_splitting_model_can_start_from_one_that_cannot_split():
    """Before any training, and before anything is split, it scores every stop the same way."""
    torch.manual_seed(0)
    old, new = RouteNet(d_model=32, layers=2, heads=4), RouteNet(d_model=32, layers=2, heads=4, split=True)
    new.start_from(old.state_dict())
    batch, first, out = InstanceBatch(DATA), torch.arange(1, 5).expand(3, -1), []
    for model, sim in ((old, RouteSimulator(batch, 4, MLPCheck())), (new, SplitSimulator(batch, 4, SplitMLPCheck()))):
        sim.step(first)
        out.append(model.scores(model.encode(batch), sim, MLPCheck()).exp())
    assert torch.allclose(*out, atol=1e-5)


def test_the_fast_fit_question_matches_the_stage_1_probability():
    check, totals = SplitMLPCheck(tau=0.4), InstanceBatch(DATA).totals[:, 1:]
    loads = torch.cat([totals, sum_totals(totals.unsqueeze(2).transpose(1, 2).expand(-1, 12, -1, -1),
                                          torch.tril(torch.ones(12, 12, dtype=torch.bool)).expand(3, -1, -1))])
    answers = check.prob_of(loads) >= 0.4
    assert 0 < answers.sum() < answers.numel()
    assert (check._says_fits(loads) == answers).all()
