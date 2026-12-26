"""Stage 5c: the reader for the published Bortfeldt & Yi instances, and distance tables in the solver.

The small file below is made up by us in the published layout. Tests that need the real data are
skipped when data/published/supplementary-material-for-ejor.zip is absent (it is not in the repo).
"""

import math

import pytest

from routing3l.instances import Instance, generate_instance
from routing3l.published import DEFAULT_ZIP, check_zip, list_published, load_published, mds, parse_published, published_results
from routing3l.solution import direct_trips, evaluate_solution, route_distance, with_trips
from routing3l.heuristics import savings

TINY = """// a made-up instance in the published layout
1 0
// n vehicles box_types items
3 1 3 6
// maxkg H W L (cm)
1000 100 100 200
0 0
1 1
50 40 30 2 0 10
2 2
20 20 20 1 1 5
50 40 30 1 0 10
3 1
30 30 30 2 0 7
// i j distance
0 1 3
0 2 4
0 3 5
1 2 5
1 3 4
2 3 3
"""


def tiny():
    return parse_published(TINY, "tiny")


def test_tiny_layout_and_units():
    d = tiny()
    assert d["container"] == {"L": 2000.0, "W": 1000.0, "H": 1000.0, "max_weight": 1000.0}
    assert len(d["boxes"]) == 6 and d["num_customers"] == 3
    assert [len(c["assigned_boxes"]) for c in d["customers"]] == [0, 2, 2, 2]
    first = d["boxes"][0]
    assert (first["length"], first["width"], first["height"], first["weight"], first["fragile"]) == (300.0, 400.0, 500.0, 10, False)
    assert d["boxes"][2]["fragile"] is True  # customer 2's first line
    assert d["distances"][1][3] == d["distances"][3][1] == 4 and d["distances"][2][2] == 0
    assert d["rules"]["lifo"] and d["goal"] == "trucks_then_distance"


@pytest.mark.parametrize("old, new", [
    ("3 1 3 6", "3 1 3 7"),            # box count does not match the header
    ("2 3 3\n", ""),                   # a pair of sites without a distance
    ("1 3 4\n", "1 3 4\n3 1 4\n"),     # a pair given twice
    ("3 1\n30 30 30 2 0 7", "3 1\n30 30 30 2 0"),  # a short box line
])
def test_tiny_broken_files_are_refused(old, new):
    assert old in TINY
    with pytest.raises(ValueError):
        parse_published(TINY.replace(old, new), "broken")


def test_table_distances_are_used():
    inst = Instance(tiny())
    assert route_distance(inst, [1, 3, 2]) == 3 + 4 + 3 + 4
    assert inst.distance(2, 1) == 5


def test_mds_is_exact_for_points_in_a_plane():
    pts = [(0, 0), (3, 0), (0, 4), (6, 8), (1, 7)]
    table = [[math.dist(p, q) for q in pts] for p in pts]
    xy = mds(table)
    for i in range(len(pts)):
        for j in range(len(pts)):
            assert math.dist(xy[i], xy[j]) == pytest.approx(table[i][j], abs=1e-9)


def test_generated_problems_still_use_straight_lines():
    inst = Instance(generate_instance(6, 5_000_123))
    for a in [0] + inst.customer_ids:
        for b in inst.customer_ids:
            p, q = ([inst.depot_xy] if a == 0 else [inst.xy[a]])[0], inst.xy[b]
            assert inst.distance(a, b) == math.hypot(p[0] - q[0], p[1] - q[1])


def test_tiny_solves_and_direct_trips_keep_the_table():
    # Customer 3 orders 60 cubes of 30 cm; at most 54 fit the 200 x 100 x 100 cm truck, so a direct trip is needed.
    big = TINY.replace("3 1 3 6", "3 1 3 64").replace("30 30 30 2 0 7", "30 30 30 60 0 7")
    inst = Instance(parse_published(big, "big"))
    trips, left = direct_trips(inst)
    assert trips and left["distances"] == inst.data["distances"]
    routes = with_trips(trips, Instance(left), savings(Instance(left)))
    checked = evaluate_solution(inst, routes, allow_split=True)
    assert not checked["infeasible_routes"]


needs_data = pytest.mark.skipif(not DEFAULT_ZIP.exists(), reason="published data not downloaded")


@needs_data
def test_real_zip_is_the_checked_one():
    assert check_zip()


@needs_data
@pytest.mark.parametrize("name, customers, boxes", [("Sha01", 5, 261), ("Sha15", 200, 4776), ("by_01", 50, 3535),
                                                    ("by_17", 199, 14230)])
def test_real_counts_match_the_paper(name, customers, boxes):
    d = load_published(name)
    assert (d["num_customers"], len(d["boxes"])) == (customers, boxes)
    assert len(list_published()) == 35


@needs_data
@pytest.mark.parametrize("name", ["Sha02", "Sha07"])
def test_real_direct_trips_load_in_their_own_order(name):
    # A trip must be loadable with its boxes in the order it records them (stage 5c fix).
    from routing3l.compiled_packer import fits_route
    from routing3l.solution import route_stops

    inst = Instance(load_published(name))
    trips, _ = direct_trips(inst)
    assert trips
    assert all(fits_route(inst.container, route_stops(inst, t), inst.rules) for t in trips)


@needs_data
def test_real_sha03_savings_finishes():
    # Sha03's road distances break the triangle inequality; split_move used to loop forever on it (stage 5c fix).
    from routing3l.solve import solve

    r = solve(load_published("Sha03"), "savings", split=True)
    assert r["trucks"] == 4 and r["direct_trips"] == 1


@needs_data
def test_published_results_of_both_versions():
    optional, forced = published_results(), published_results(forced=True)
    assert optional.keys() == forced.keys() == set(list_published())
    assert (optional["by_18"]["trucks"], optional["by_18"]["distance"]) == (65, 3647.1)
    assert (forced["by_18"]["trucks"], forced["by_18"]["distance"]) == (64, 3665.6)
    assert all(r["runs"] == 10 for r in [*optional.values(), *forced.values()])
