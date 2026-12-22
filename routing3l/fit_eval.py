"""Shared evaluation for fit predictors (simple rules now, the neural network later).

Two kinds of numbers:
  * classification: accuracy overall and on the hard part (within 2 customers of the
    truck's limit), plus log-loss (how good the probabilities are);
  * decoder simulation: replays each truck in the dataset the way the GA's decoder
    would fill it under "trust no, verify yes" at threshold tau:
        for each next question, if the predictor gives P(fit) < tau -> end the truck
        (no packer call); otherwise ask the packer and end the truck if it says no.
    This gives packer time saved and how often a truck is ended too early.

Packer times per call come from the step-1 profile of 50-customer runs (median of the
4 instances): about 0.65 ms for "fits" and 2.4 ms for "doesn't fit".
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

FIT_MS, NOFIT_MS = 0.65, 2.4


def load_split(split: str, data_dir: Path = Path("data"), tags: tuple[str, ...] = ("",)) -> dict[str, np.ndarray]:
    """One split of the fit dataset; with several tags (e.g. "_rules_normal", "_rules_large"), their rows joined."""
    parts = []
    for tag in tags:
        with np.load(data_dir / f"fit_{split}{tag}.npz") as f:
            parts.append({k: f[k] for k in f.files})
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def classification(p: np.ndarray, label: np.ndarray, offset: np.ndarray) -> dict[str, float]:
    pred = p >= 0.5
    hard = np.abs(offset) <= 2
    eps = 1e-7
    logloss = -np.mean(label * np.log(p + eps) + (~label) * np.log(1 - p + eps))
    return {
        "accuracy": float((pred == label).mean()),
        "accuracy_hard": float((pred[hard] == label[hard]).mean()),
        "log_loss": float(logloss),
        "false_fit_rate": float((pred & ~label).sum() / max((~label).sum(), 1)),  # says fits, packer says no
        "false_nofit_rate": float((~pred & label).sum() / max(label.sum(), 1)),  # says no, packer says fits
    }


def _trucks(ncust: np.ndarray) -> list[tuple[int, int]]:
    """Row ranges of each truck: a truck's first question always has 2 customers."""
    starts = np.flatnonzero(ncust == 2)
    ends = np.append(starts[1:], len(ncust))
    return list(zip(starts.tolist(), ends.tolist()))


def simulate_trust_no(p: np.ndarray, data: dict[str, np.ndarray], taus: list[float]) -> list[dict[str, float]]:
    label, offset, ncust = data["label"], data["offset"], data["ncust"]
    trucks = _trucks(ncust)
    # Questions the greedy decoder actually asks: everything up to and including the first failure.
    asked = offset <= 0  # offset -99 (last truck, no failure) is included
    greedy_ms = float(np.where(label, FIT_MS, NOFIT_MS)[asked].sum())
    greedy_calls = int(asked.sum())
    rows = []
    for tau in taus:
        ms = calls = early = lost = 0
        for s, e in trucks:
            greedy_len = None
            chosen = None
            for i in range(s, e):
                if not asked[i]:
                    break
                if greedy_len is None and not label[i]:
                    greedy_len = int(ncust[i]) - 1
                if chosen is None:
                    if p[i] < tau:
                        chosen = int(ncust[i]) - 1
                    else:
                        calls += 1
                        ms += FIT_MS if label[i] else NOFIT_MS
                        if not label[i]:
                            chosen = int(ncust[i]) - 1
            last = max(i for i in range(s, e) if asked[i])
            greedy_len = greedy_len if greedy_len is not None else int(ncust[last])
            chosen = chosen if chosen is not None else int(ncust[last])
            if chosen < greedy_len:
                early += 1
                lost += greedy_len - chosen
        rows.append({
            "tau": tau,
            "packer_calls_kept": calls / greedy_calls,
            "packer_time_kept": ms / greedy_ms,
            "packer_speedup": greedy_ms / max(ms, 1e-9),
            "trucks_ended_early": early / len(trucks),
            "customers_lost_per_truck": lost / len(trucks),
        })
    return rows


def simulate_boundary(p: np.ndarray, data: dict[str, np.ndarray], taus: list[float]) -> list[dict[str, float]]:
    """Design from step 1: predict where each truck fills up, then verify only that route.

    For each truck the predictor scores every prefix; the guess is the prefix just before the
    first one with P(fit) < tau. The packer checks the guess; if it says no, step back one
    customer and check again, until it says yes (one customer always fits). Every chosen truck
    is therefore confirmed by the packer. A truck can end earlier than greedy (lost customers)
    or later (the packer fitted a longer route that greedy never reached; still feasible).
    The dataset only holds prefixes up to 3 past the first failure; a guess beyond that is
    capped there and counted in "ran_past_data".
    """
    label, offset, ncust = data["label"], data["offset"], data["ncust"]
    trucks = _trucks(ncust)
    asked = offset <= 0
    greedy_ms = float(np.where(label, FIT_MS, NOFIT_MS)[asked].sum())
    greedy_calls = int(asked.sum())
    rows = []
    for tau in taus:
        ms = calls = early = late = lost = gained = past = 0
        for s, e in trucks:
            idx = {int(ncust[i]): i for i in range(s, e)}  # prefix length -> row
            fail_rows = [i for i in range(s, e) if asked[i] and not label[i]]
            greedy_len = int(ncust[fail_rows[0]]) - 1 if fail_rows else max(int(ncust[i]) for i in range(s, e) if asked[i])
            below = [i for i in range(s, e) if p[i] < tau]
            if below:
                guess = int(ncust[below[0]]) - 1
            else:
                guess = int(ncust[e - 1])
                past += fail_rows != []  # predictor never said "no" within the data
            k = guess
            while k >= 2:
                calls += 1
                ok = bool(label[idx[k]])
                ms += FIT_MS if ok else NOFIT_MS
                if ok:
                    break
                k -= 1
            if k < greedy_len:
                early += 1
                lost += greedy_len - k
            elif k > greedy_len:
                late += 1
                gained += k - greedy_len
        n = len(trucks)
        rows.append({
            "tau": tau,
            "packer_calls_kept": calls / greedy_calls,
            "packer_time_kept": ms / greedy_ms,
            "packer_speedup": greedy_ms / max(ms, 1e-9),
            "trucks_ended_early": early / n,
            "customers_lost_per_truck": lost / n,
            "trucks_ended_later": late / n,
            "customers_gained_per_truck": gained / n,
            "ran_past_data": past / n,
        })
    return rows
