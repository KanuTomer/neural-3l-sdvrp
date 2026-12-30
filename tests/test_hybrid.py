import random
import sys
from itertools import islice
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import run_hybrid as h  # noqa: E402
from routing3l.heuristics import savings  # noqa: E402
from routing3l.instances import Instance, load_instances, make_realistic  # noqa: E402
from routing3l.solution import direct_trips, evaluate_solution  # noqa: E402

SEED = 5_400_000


@pytest.fixture(scope="module")
def data():
    return h.problem("L20", SEED)


@pytest.mark.parametrize("arm", h.ARMS)
def test_every_version_gives_a_valid_answer_in_its_time(data, arm):
    h.run_arm(data, arm, 0.5, 1)  # compile first
    r = h.run_arm(data, arm, 1.5, 1)  # raises if a box is missing or a truck can't be loaded
    assert r["trucks"] > 0 and r["cleaned"] >= 1 and r["seconds"] < 4
    assert r["cpu"] > 0  # above 1 here: outside the workers torch uses several threads
    assert (r["gens"] is None) == (not arm.startswith("ga"))


@pytest.mark.parametrize("kind", ["savings", "network"])
def test_rounds_give_valid_and_different_plans_best_first(kind):
    left = direct_trips(Instance(h.problem("R20", SEED)))[1]
    inst = Instance(left)
    search = h.Search(inst, h.time.perf_counter(), 1000)
    two = list(islice(h.rounds(kind, left, search, random.Random(1)), 2))
    for plans in two:
        assert len(plans) == len(inst.customer_ids)
        assert [search.key(p) for p in plans] == sorted(search.key(p) for p in plans)
        assert evaluate_solution(inst, plans[0], allow_split=True)["infeasible_routes"] == 0
    assert len({str(p) for plans in two for p in plans}) > len(inst.customer_ids)


def test_full_speed_can_be_asked_for():
    h.full_speed()  # raises if Windows refuses; does nothing elsewhere


def test_savings_without_noise_is_unchanged_and_repeats(data):
    inst = Instance(direct_trips(Instance(data))[1])
    assert savings(inst) == savings(inst, 0.0, random.Random(1))
    assert savings(inst, 0.3, random.Random(1)) == savings(inst, 0.3, random.Random(1))


def test_cleaning_keeps_the_best_and_skips_repeats(data):
    inst = Instance(direct_trips(Instance(data))[1])
    search = h.Search(inst, h.time.perf_counter(), 1000)
    plan = savings(inst)
    cleaned = search.clean_all([plan, plan])
    assert len(cleaned) == 1 and search.best == cleaned[0] and search.best_key <= search.key(plan)
    late = h.Search(inst, h.time.perf_counter() - 10, 1)  # no time left: one plan is still made ready
    out = late.clean_all([plan, [r[::-1] for r in plan]])
    assert late.best is not None and len(out) == 2 and len(late.seen) == 1


@pytest.mark.parametrize("name", h.SETS)
def test_the_test_seeds_give_the_test_problems(name):
    path = h.ROOT / "data" / f"test_{name}.json"
    if not path.exists():
        pytest.skip("test set not made")
    saved = load_instances(path)
    for i in (0, len(saved) - 1):
        assert h.problem(name, h.TEST_SEEDS[name] + i) == make_realistic(saved[i])
