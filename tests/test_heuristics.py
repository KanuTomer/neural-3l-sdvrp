"""The classical methods must obey the same rules as the GA: every customer once, every truck loadable."""

import pytest

from routing3l.heuristics import METHODS, fits, nearest, run_heuristic, savings, two_opt
from routing3l.instances import Instance, generate_instance
from routing3l.solution import route_distance


def tiny(points, depot=(0, 0)):
    """An instance with one small box per customer, so loading never limits the route."""
    customers = [{"customer_id": 0, "x": depot[0], "y": depot[1], "is_depot": True, "assigned_boxes": []}]
    boxes = []
    for i, (x, y) in enumerate(points, 1):
        customers.append({"customer_id": i, "x": x, "y": y, "is_depot": False, "assigned_boxes": [f"b{i}"]})
        boxes.append({"box_id": f"b{i}", "length": 100, "width": 100, "height": 100})
    return Instance({"container": {"L": 4000, "W": 1800, "H": 1800}, "customers": customers, "boxes": boxes})


@pytest.mark.parametrize("method", list(METHODS))
def test_everyone_served_once_and_every_truck_loads(method):
    result = run_heuristic(generate_instance(30, 21), method)  # raises if anyone is missed or repeated
    assert result["infeasible_routes"] == 0
    assert result["trucks"] >= 2  # loading really limited the trucks
    assert result["packer_calls"] > 0


def test_nearest_visits_in_order_of_distance():
    assert nearest(tiny([(30, 0), (10, 0), (20, 0)])) == [[2, 3, 1]]


def test_savings_joins_neighbours_but_not_opposite_sides():
    """Customers 1 and 2 are together; 3 is straight across the depot, so joining it saves nothing."""
    routes = savings(tiny([(100, 0), (110, 0), (-100, 0)]))
    assert sorted(sorted(r) for r in routes) == [[1, 2], [3]]


def test_two_opt_uncrosses_a_route_and_keeps_trucks():
    inst = tiny([(0, 10), (10, 10), (10, 0)])  # a square with the depot at one corner
    assert route_distance(inst, two_opt(inst, [[2, 1, 3]])[0]) == pytest.approx(40)

    real = Instance(generate_instance(30, 22))
    before = nearest(real)
    after = two_opt(real, before)
    assert [sorted(r) for r in after] == [sorted(r) for r in before]
    assert all(fits(real, r) for r in after)
    assert sum(route_distance(real, r) for r in after) <= sum(route_distance(real, r) for r in before)
