"""The compiled packer must give exactly the answers of the original, for whole and split orders."""

import pytest
import torch

from routing3l.compiled_check import CompiledCheck, SplitCompiledCheck
from routing3l.instances import Instance, generate_instance, make_realistic
from routing3l.solution import direct_trips
from routing3l.simulator import InstanceBatch, PackerCheck, RouteSimulator, SplitPackerCheck, SplitSimulator


@pytest.mark.parametrize("orders, rules", [("large", False), ("normal", False), ("large", True), ("normal", True),
                                           ("mixed", True)])  # mixed: many identical boxes (stage 5d)
@pytest.mark.parametrize("split", [True, False])
def test_same_routes_and_boxes_as_the_original_packer(orders, split, rules):
    data = [generate_instance(15, 5_300_500 + i, orders=orders) for i in range(4)]
    if rules:  # stage 5: weights, fragile boxes and the loading rules; orders too big for one truck go first
        data = [direct_trips(Instance(make_realistic(d)))[1] for d in data]
    simulator = SplitSimulator if split else RouteSimulator
    original, compiled = (SplitPackerCheck, SplitCompiledCheck) if split else (PackerCheck, CompiledCheck)
    torch.manual_seed(0)
    a, b = simulator(InstanceBatch(data), 6, original()), simulator(InstanceBatch(data), 6, compiled())
    while not a.finished.all():
        assert (a.allowed() == b.allowed()).all()
        action = torch.multinomial(a.allowed().float().flatten(0, 1), 1).view(4, 6)
        # Random choices go home too often to fill trucks; here only a truck with nothing else to do goes home.
        stay = a.allowed().clone()
        stay[..., 0] = ~stay[..., 1:].any(-1)
        action = torch.where(a.totals[..., 0] < 0.6, torch.multinomial(stay.float().flatten(0, 1), 1).view(4, 6), action)
        a.step(action)
        b.step(action)
    assert a.routes() == b.routes()
    assert (a.distance == b.distance).all()
