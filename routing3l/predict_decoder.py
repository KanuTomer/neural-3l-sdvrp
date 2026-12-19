"""GA decoder that predicts where each truck fills up, then lets the packer check that route.

For each truck:
  1. the predictor scores every prefix of the remaining customers; the guess is the prefix
     just before the first one with P(fit) < tau;
  2. the packer checks the guess. If it says no, drop the last customer and check again.

So every truck is still confirmed by the packer (no infeasible routes), but the packer is
asked about 1-2 routes per truck instead of every prefix. The risk is quality: a truck can
be closed earlier than the packer would have allowed.

The routes depend only on the customer order (never on what is cached), so an order always
gets the same score, as in the packer-only decoder.

Cost savers: predictions are cached per route, and the whole population is decoded in step
(truck 1 of every order, then truck 2, ...) so all missing predictions go in one batch.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from routing3l.fit_features import box_features
from routing3l.fit_mlp import NumpyFitMLP, running_features
from routing3l.ga_baseline_c import PackingDecoder
from routing3l.instances import CONTAINER, Instance

VOL_CAP = 0.80  # no route in the train or val split fits above 79.6% fill: call it "no" without the network


class _Predictor:
    """Per-instance lookup tables. Customer index n (one past the last) is an empty padding customer."""

    def __init__(self, inst: Instance) -> None:
        self.inst = inst
        self.index = {cid: i for i, cid in enumerate(inst.customer_ids)}
        # mm, rounded exactly as in scripts/build_fit_dataset.py
        self.boxes = [np.array([[round(b[k]) for k in ("length", "width", "height")] for b in inst.boxes[cid]], dtype=np.int16)
                      for cid in inst.customer_ids]
        truck = CONTAINER["L"] * CONTAINER["W"] * CONTAINER["H"]
        self.vol = np.array([b.astype(np.float64).prod(1).sum() / truck for b in self.boxes] + [0.0])

    def prob(self, idx: np.ndarray, ask: np.ndarray) -> np.ndarray:
        """idx [B, K] customer indices -> P(first k+1 customers fit) [B, K]; only where ask is True."""
        raise NotImplementedError


class LogisticPredictor(_Predictor):
    """Not a neural network: the logistic rules from scripts/fit_baselines.py, as a control.

    'A_volume_only' is just a cut-off on how full the truck is; 'B_14_features' is a weighted sum
    of 14 hand-made features (fit_features.py), built here from per-customer totals."""

    def __init__(self, inst: Instance, rule: str, path: str | Path = "results/fit_baselines.json") -> None:
        super().__init__(inst)
        m = json.loads(Path(path).read_text(encoding="utf-8"))[rule]
        w, mean, std = (np.array(m[k], dtype=np.float64) for k in ("weights", "mean", "std"))
        self.w, self.b = w / std, m["bias"] - float(mean / std @ w)
        self.volume_only = rule == "A_volume_only"
        if not self.volume_only:
            one = np.ones(1, dtype=np.int64)
            per = np.stack([box_features(b[None], one * len(b), one)[0] for b in self.boxes] + [np.zeros(14)]).astype(np.float64)
            per[:, 2] = [len(b) for b in self.boxes] + [0]  # boxes
            per[:, 7:10] *= per[:, 2:3]                     # means -> sums, so they add up along the route
            self.sums, self.maxs = per[:, [0, 2, 7, 8, 9, 10, 11, 12, 13]], per[:, 4:7]

    def features(self, idx: np.ndarray) -> np.ndarray:
        s = np.cumsum(self.sums[idx], axis=1)
        x = np.empty((*idx.shape, 14))
        x[..., [0, 2, 7, 8, 9, 10, 11, 12, 13]] = s
        x[..., 4:7] = np.maximum.accumulate(self.maxs[idx], axis=1)
        x[..., 7:10] /= s[..., 1:2]
        x[..., 1] = x[..., 0] ** 2
        x[..., 2] /= 50.0
        x[..., 3] = np.arange(1, idx.shape[1] + 1) / 20.0  # customers
        return x

    def prob(self, idx: np.ndarray, ask: np.ndarray) -> np.ndarray:
        z = (np.cumsum(self.vol[idx], axis=1) * self.w[0] if self.volume_only else self.features(idx) @ self.w) + self.b
        return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


class MLPPredictor(_Predictor):
    """Tiny running-totals network. Each customer's totals are precomputed, then summed along the route."""

    SUMS = [0, 2, 6, 7, 8, 9, 10, 11, 12]  # columns of running_features that add up
    MAXS = [3, 4, 5, 13]                   # columns that take the largest so far

    def __init__(self, inst: Instance, path: str | Path = "results/fit_mlp.npz") -> None:
        super().__init__(inst)
        self.net = NumpyFitMLP(path)
        per = np.stack([running_features(b)[-1] for b in self.boxes] + [np.zeros(14, dtype=np.float32)]).astype(np.float64)
        self.sums, self.maxs = per[:, self.SUMS], per[:, self.MAXS]

    def features(self, idx: np.ndarray) -> np.ndarray:
        x = np.empty((*idx.shape, 14))
        x[..., self.SUMS] = np.cumsum(self.sums[idx], axis=1)
        x[..., self.MAXS] = np.maximum.accumulate(self.maxs[idx], axis=1)
        x[..., 1] = x[..., 0] ** 2
        return x

    def prob(self, idx: np.ndarray, ask: np.ndarray) -> np.ndarray:
        return self.net.prob(self.features(idx))


class FitNetPredictor(_Predictor):
    """Attention network, PyTorch on one CPU thread (each GA worker has one core)."""

    def __init__(self, inst: Instance, path: str | Path = "results/fit_model_small.pt") -> None:
        super().__init__(inst)
        import torch

        from routing3l.fit_model import FitNet
        torch.set_num_threads(1)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        self.torch = torch
        self.model = FitNet(ck["d_model"], ck["layers"]).eval()
        self.model.load_state_dict(ck["state_dict"])
        self.nbox = np.array([len(b) for b in self.boxes] + [0])
        self.model(torch.zeros((1, 4, 3), dtype=torch.int16) + 100)  # warm up before the GA's clock starts

    def prob(self, idx: np.ndarray, ask: np.ndarray) -> np.ndarray:
        ends = np.cumsum(self.nbox[idx], axis=1)  # boxes loaded after each customer
        lengths = ask.sum(1)
        T = int((ends * ask).max(initial=1))
        dims = np.zeros((len(idx), T, 3), dtype=np.int16)
        for r, n in enumerate(lengths):
            if n:
                boxes = np.concatenate([self.boxes[i] for i in idx[r, :n]])
                dims[r, :len(boxes)] = boxes
        with self.torch.inference_mode():
            p = self.torch.sigmoid(self.model(self.torch.from_numpy(dims))).numpy()
        return np.take_along_axis(p, np.minimum(ends, T) - 1, axis=1)


class PredictLimitDecoder(PackingDecoder):
    def __init__(self, inst: Instance, predictor: _Predictor, tau: float, cache_limit: int = 500_000) -> None:
        super().__init__(inst, cache_limit)
        self.predictor, self.tau = predictor, tau
        self.says_fit: dict[tuple[int, ...], bool] = {}  # predictions, per route
        self.predict_seconds = 0.0
        self.predicted_trucks = self.predict_batches = 0

    def _known_guess(self, order: list[int], i: int) -> int | None:
        """Customers the predictor would load from position i, or None if a prediction is missing."""
        for k in range(2, len(order) - i + 1):
            yes = self.says_fit.get(tuple(order[i:i + k]))
            if yes is None:
                return None
            if not yes:
                return k - 1
        return len(order) - i

    def _predict(self, todo: list[tuple[list[int], int]]) -> list[int]:
        t = time.perf_counter()
        pred = self.predictor
        K = max(len(order) - i for order, i in todo)
        idx = np.full((len(todo), K), len(pred.boxes))
        for r, (order, i) in enumerate(todo):
            idx[r, :len(order) - i] = [pred.index[c] for c in order[i:]]
        vol = np.cumsum(pred.vol[idx], axis=1)
        ask = (vol <= VOL_CAP) & (idx < len(pred.boxes))
        K = max(int(ask.sum(1).max()), 1)
        yes = np.zeros((len(todo), idx.shape[1] + 1), dtype=bool)
        yes[:, :K] = (pred.prob(idx[:, :K], ask[:, :K]) >= self.tau) & ask[:, :K]
        yes[:, 0] = True  # one customer always fits an empty truck
        guesses = np.argmin(yes, axis=1)  # first "no" = number of customers before it
        if len(self.says_fit) >= self.cache_limit:
            self.says_fit.clear()
        out = []
        for (order, i), g in zip(todo, guesses.tolist()):
            for k in range(2, g + 1):
                self.says_fit[tuple(order[i:i + k])] = True
            if g < len(order) - i:
                self.says_fit[tuple(order[i:i + g + 1])] = False
            out.append(g)
        self.predict_seconds += time.perf_counter() - t
        self.predicted_trucks += len(todo)
        self.predict_batches += 1
        return out

    def decode_many(self, orders: list[list[int]]) -> list[list[list[int]]]:
        pos, routes = [0] * len(orders), [[] for _ in orders]
        active = [j for j, o in enumerate(orders) if o]
        while active:
            guess = {j: self._known_guess(orders[j], pos[j]) for j in active}
            missing = [j for j in active if guess[j] is None]
            if missing:
                guess.update(zip(missing, self._predict([(orders[j], pos[j]) for j in missing])))
            for j in active:
                i, k = pos[j], guess[j]
                while k > 1 and not self.fits(orders[j][i:i + k]):
                    k -= 1
                routes[j].append(orders[j][i:i + k])
                pos[j] = i + k
            active = [j for j in active if pos[j] < len(orders[j])]
        return routes

    def decode(self, order: list[int]) -> list[list[int]]:
        return self.decode_many([order])[0]


PREDICTORS = {
    "mlp": MLPPredictor,
    "fitnet": FitNetPredictor,
    "volume": lambda inst: LogisticPredictor(inst, "A_volume_only"),
    "logistic": lambda inst: LogisticPredictor(inst, "B_14_features"),
}


def make_decoder(inst: Instance, model: str, tau: float) -> PackingDecoder:
    """model: 'packer' (baseline C as is) or a key of PREDICTORS."""
    if model == "packer":
        return PackingDecoder(inst)
    return PredictLimitDecoder(inst, PREDICTORS[model](inst), tau)
