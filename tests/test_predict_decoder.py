"""Checks for the predict-the-limit decoder: same numbers as training, and only valid routes."""

import random

import numpy as np
import pytest
import torch

from routing3l.fit_features import box_features
from routing3l.fit_mlp import running_features
from routing3l.ga_baseline_c import GAConfig, run_ga
from routing3l.instances import Instance, generate_instance
from routing3l.predict_decoder import FitNetPredictor, LogisticPredictor, MLPPredictor, make_decoder
from routing3l.solution import evaluate_solution


@pytest.fixture(scope="module")
def inst():
    return Instance(generate_instance(50, 850))


def _windows(inst, n=6, k=12):
    rng = random.Random(1)
    return np.array([rng.sample(range(len(inst.customer_ids)), k) for _ in range(n)])


def test_mlp_features_match_training_features(inst):
    p, idx = MLPPredictor(inst), _windows(inst)
    fast = p.features(idx)
    for r, row in enumerate(idx):
        for k in range(len(row)):
            slow = running_features(np.concatenate([p.boxes[i] for i in row[:k + 1]]))[-1]
            np.testing.assert_allclose(fast[r, k], slow, rtol=1e-4, atol=1e-5)


def test_logistic_features_match_training_features(inst):
    p, idx = LogisticPredictor(inst, "B_14_features"), _windows(inst)
    fast = p.features(idx)
    for r, row in enumerate(idx):
        for k in range(len(row)):
            dims = np.concatenate([p.boxes[i] for i in row[:k + 1]])
            slow = box_features(dims[None], np.array([len(dims)]), np.array([k + 1]))[0]
            np.testing.assert_allclose(fast[r, k], slow, rtol=1e-4, atol=1e-5)


def test_fitnet_batched_matches_one_prefix_at_a_time(inst):
    p, idx = FitNetPredictor(inst), _windows(inst)
    idx[0, 5:] = len(p.boxes)  # padding, as for the last customers of an order
    ask = idx < len(p.boxes)
    fast = p.prob(idx, ask)
    for r, k in [(0, 0), (0, 4), (1, 3), (2, 11), (5, 7)]:
        dims = np.concatenate([p.boxes[i] for i in idx[r, :k + 1]])
        with torch.no_grad():
            slow = torch.sigmoid(p.model(torch.from_numpy(dims[None])))[0, -1].item()
        assert fast[r, k] == pytest.approx(slow, abs=1e-4)


@pytest.mark.parametrize("model", ["mlp", "fitnet", "volume", "logistic"])
def test_routes_are_valid_and_depend_only_on_the_order(inst, model):
    rng = random.Random(2)
    orders = [rng.sample(inst.customer_ids, 50) for _ in range(6)]
    together = make_decoder(inst, model, 0.3).decode_many(orders)
    for order, routes in zip(orders, together):
        assert [c for r in routes for c in r] == order
        assert evaluate_solution(inst, routes)["infeasible_routes"] == 0
        assert make_decoder(inst, model, 0.3).decode(order) == routes  # fresh caches, same answer


def test_ga_score_matches_final_check():
    r = run_ga(generate_instance(50, 851), GAConfig(gens=5), lambda i: make_decoder(i, "mlp", 0.3), "mlp:0.3")
    assert r["infeasible_routes"] == 0
    assert r["best_score"] == pytest.approx(r["total_distance"])
