"""Stage 3: large orders, the checker for split deliveries, and the methods that split."""

import time
import random

import pytest

from routing3l.ga_baseline_c import GAConfig, PackingDecoder, run_ga
from routing3l.ga_proposed import SplitLimit, run_proposed
from routing3l.heuristics import MOVE_METHODS, run_heuristic, savings
from routing3l.instances import Instance, generate_instance
from routing3l import compiled_packer
from routing3l.packer import fits_best_of_4, pack_best_of_4
from routing3l.solution import customer_of, evaluate_solution
from routing3l.split import SplitDecoder, WholeDecoder, split_move


@pytest.fixture(scope="module")
def inst():
    return Instance(generate_instance(6, 5_300_000, orders="large"))


def ids(inst, c):
    return [b["box_id"] for b in inst.boxes[c]]


def test_large_orders_fill_about_a_quarter_of_a_truck():
    data = [generate_instance(20, 5_300_000 + i, orders="large") for i in range(10)]
    orders = [boxes for d in data for boxes in Instance(d).boxes.values()]
    assert data[0]["name"] == "L20_s5300000"
    assert all(10 <= len(boxes) <= 18 for boxes in orders)
    volume = sum(b["length"] * b["width"] * b["height"] for boxes in orders for b in boxes) / len(orders)
    assert 0.2 < volume / (4000 * 1800 * 1800) < 0.3


def test_split_delivery_is_scored(inst):
    whole = evaluate_solution(inst, [[c] for c in inst.customer_ids])
    first, rest = ids(inst, 1)[:4], ids(inst, 1)[4:]
    split = evaluate_solution(inst, [[(1, first)], [(1, rest)]] + [[c] for c in (2, 3, 4, 5, 6)], allow_split=True)
    # Customer 1 now costs two round trips instead of one.
    assert split["total_distance"] == pytest.approx(whole["total_distance"] + whole["routes"][0]["distance"])
    assert (split["trucks"], split["split_customers"], split["extra_stops"]) == (7, 1, 1)
    assert (whole["trucks"], whole["split_customers"], whole["extra_stops"]) == (6, 0, 0)
    assert split["infeasible_routes"] == 0
    assert split["routes"][0]["fill"] + split["routes"][1]["fill"] == pytest.approx(whole["routes"][0]["fill"])


def test_an_overloaded_truck_is_reported(inst):
    assert evaluate_solution(inst, [inst.customer_ids])["infeasible_routes"] == 1


@pytest.mark.parametrize("case", ["split not allowed", "box lost", "box twice", "no boxes", "wrong customer",
                                  "same truck twice", "customer missing", "unknown customer"])
def test_bad_solutions_are_rejected(inst, case):
    a, others = ids(inst, 1), [[c] for c in (2, 3, 4, 5, 6)]
    routes = {
        "split not allowed": [[(1, a[:4])], [(1, a[4:])]] + others,
        "box lost": [[(1, a[:4])], [(1, a[5:])]] + others,
        "box twice": [[(1, a[:5])], [(1, a[4:])]] + others,
        "no boxes": [[1], [(1, [])]] + others,
        "wrong customer": [[(1, a + ids(inst, 2)[:1])], [(2, ids(inst, 2)[1:])]] + others[1:],
        "same truck twice": [[(1, a[:4]), 2, (1, a[4:])]] + others[1:],
        "customer missing": others,
        "unknown customer": [[1], [7]] + others,
    }[case]
    with pytest.raises(ValueError, match="Bad solution"):
        evaluate_solution(inst, routes, allow_split=case != "split not allowed")


def test_the_fast_packing_checks_give_the_same_answers():
    rng, answers = random.Random(0), []
    for i in range(6):
        data = generate_instance(20, 5_300_100 + i, orders=("large", "normal")[i % 2])
        for _ in range(50):
            boxes = rng.sample(data["boxes"], rng.randint(20, 40))
            answers.append(fits_best_of_4(data["container"], boxes))
            assert answers[-1] == pack_best_of_4(data["container"], boxes)["feasible"]
            assert answers[-1] == compiled_packer.fits_best_of_4(data["container"], boxes)
    assert 50 < sum(answers) < 250  # both answers are really tested


@pytest.fixture(scope="module")
def big():
    return Instance(generate_instance(20, 5_300_200, orders="large"))


def test_cutting_an_ordering_with_splits(big):
    decoder, splits = SplitDecoder(big), 0
    for seed in range(5):
        order = random.Random(seed).sample(big.customer_ids, 20)
        whole, split, best = decoder.decode_whole(order), decoder.decode_split(order), decoder.decode(order)
        assert whole == PackingDecoder(big).decode(order) == WholeDecoder(big).decode(order)
        checked = evaluate_solution(big, split, allow_split=True)
        assert checked["infeasible_routes"] == 0
        visits = [customer_of(s) for r in split for s in r]
        assert list(dict.fromkeys(visits)) == order  # still in the same order
        assert decoder.distance(best) == min(decoder.distance(whole), decoder.distance(split))
        splits += checked["split_customers"]
    assert splits > 0


def test_split_move_stops_at_its_deadline(big):
    decoder = SplitDecoder(big)
    before = [[c] for c in big.customer_ids]
    assert split_move(decoder, before, deadline=time.perf_counter() - 1) == before
    assert split_move(decoder, before, deadline=time.perf_counter() + 1e6) == split_move(decoder, before)


def test_split_move_shortens_routes(big):
    decoder, before = SplitDecoder(big), savings(big)
    moved, split = split_move(decoder, before, max_parts=1), split_move(decoder, before)
    assert evaluate_solution(big, moved)["infeasible_routes"] == 0  # max_parts=1 never splits
    checked = evaluate_solution(big, split, allow_split=True)
    assert checked["infeasible_routes"] == 0 and checked["split_customers"] > 0
    assert decoder.distance(split) < decoder.distance(moved) <= decoder.distance(before)


def test_joining_routes_puts_a_customers_boxes_in_one_stop(big):
    decoder = SplitDecoder(big)
    a = decoder.ids[1]
    join = SplitLimit(big, decoder).join
    assert join([2, (1, a[:3])], [(1, a[3:]), 4]) == [2, 1, 4]
    assert join([2, (1, a[2:4])], [(1, a[:1])]) == [2, (1, (a[0], a[2], a[3]))]


def test_every_method_gives_valid_split_solutions():
    """The checker raises if a box is lost, delivered twice or given to the wrong customer."""
    for orders in ("large", "normal"):
        data, cfg = generate_instance(12, 5_300_300, orders=orders), GAConfig(pop_size=12, gens=4, seed=1)
        results = [run_heuristic(data, m) for m in MOVE_METHODS]
        results.append(run_ga(data, cfg, SplitDecoder, allow_split=True))
        results.append(run_proposed(data, cfg, SplitDecoder))
        assert all(r["infeasible_routes"] == 0 for r in results)
    assert run_proposed(data, cfg, WholeDecoder)["routes"] == run_proposed(data, cfg)["routes"]
