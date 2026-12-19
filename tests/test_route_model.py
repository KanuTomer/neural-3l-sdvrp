"""The route builder must only make legal choices, and its probabilities must be usable for training."""

import pytest
import torch

from routing3l.instances import Instance, generate_instance
from routing3l.route_model import RouteNet, build_routes
from routing3l.simulator import InstanceBatch, MLPCheck, PackerCheck, RouteSimulator
from routing3l.solution import evaluate_solution

DATA = [generate_instance(12, 5_000_100 + i) for i in range(3)]


@pytest.fixture
def model():
    torch.manual_seed(0)
    return RouteNet(d_model=32, layers=2, heads=4)


@pytest.mark.parametrize("greedy", [True, False])
def test_every_solution_is_legal_and_loadable(model, greedy):
    sim, logp = build_routes(model, InstanceBatch(DATA), PackerCheck(), MLPCheck(), greedy)
    assert logp.shape == (3, 12) and (logp <= 0).all()
    for b, data in enumerate(DATA):
        for k, routes in enumerate(sim.routes()[b]):
            checked = evaluate_solution(Instance(data), routes)  # raises if anyone is missed or repeated
            assert checked["infeasible_routes"] == 0
            assert routes[0][0] == k + 1  # try k starts with customer k+1
            assert checked["total_distance"] == pytest.approx(sim.distance[b, k].item(), abs=1e-3)


def test_probabilities_sum_to_one_and_skip_served_customers(model):
    batch = InstanceBatch(DATA)
    sim = RouteSimulator(batch, 12, MLPCheck())
    enc = model.encode(batch)
    first = torch.arange(1, 13).expand(3, -1)
    sim.step(first)
    p = model.scores(enc, sim, MLPCheck()).exp()
    assert torch.allclose(p.sum(-1), torch.ones(3, 12), atol=1e-5)
    assert (p.gather(-1, first[..., None]) == 0).all()


def test_numbering_of_customers_does_not_matter(model):
    """Reversing the customer list must reverse the scores, not change them."""
    data = DATA[0]
    n = data["num_customers"]
    flipped = {**data, "customers": [data["customers"][0]] + [
        {**c, "customer_id": i} for i, c in enumerate(reversed(data["customers"][1:]), 1)]}
    out = []
    for d, first in ((data, 1), (flipped, n)):
        batch = InstanceBatch([d])
        sim = RouteSimulator(batch, 1, MLPCheck())
        sim.step(torch.tensor([[first]]))
        out.append(model.scores(model.encode(batch), sim, MLPCheck())[0, 0].exp())
    assert torch.allclose(out[0][1:], out[1][1:].flip(0), atol=1e-5)


def test_training_signal_reaches_every_weight(model):
    sim, logp = build_routes(model, InstanceBatch(DATA), MLPCheck(), MLPCheck(), greedy=False)
    d = sim.distance.float()
    ((d - d.mean(1, keepdim=True)) * logp).mean().backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.isfinite().all(), name
        assert p.grad.abs().sum() > 0, name
