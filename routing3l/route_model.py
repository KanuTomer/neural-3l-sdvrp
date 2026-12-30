"""The neural route builder: an attention model that picks the next customer, one at a time.

Same idea as Kool et al. (2019) and POMO (Kwon et al., 2020), with 3D loading added.

  Encoder (once per instance): every customer and the depot becomes a vector. Attention layers
    let each one look at all the others, so a customer's vector also says who is nearby and how
    big their boxes are.
  Decoder (once per step): from where the truck is and what it carries, score every allowed
    next stop. A softmax turns the scores into probabilities.

Besides the vectors, each possible stop gets a few plain numbers (how far, how far from home,
the stage 1 tiny network's P(fit)). They go through a very small network and are added to the
score, so the model doesn't have to rediscover distance from coordinates.

With split delivery (stage 3) each stop gets three more numbers, because they change while the routes
are built: the volume still waiting there, its share of the whole order, and the truck's load so far.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from routing3l.instances import GRID
from routing3l.simulator import InstanceBatch, LoadCheck, MLPCheck, RouteSimulator, SplitSimulator, add_totals

TOTALS = 14     # running totals, see fit_mlp.py
PAIR_FEATS, SPLIT_FEATS = 5, 3
CLIP = 10.0     # scores are squashed to +-10 so early training keeps exploring


class EncoderLayer(nn.Module):
    def __init__(self, d: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        q, k, v = (_heads(x, self.heads) for x in self.qkv(self.norm1(h)).chunk(3, -1))
        h = h + self.out(_unheads(F.scaled_dot_product_attention(q, k, v)))
        return h + self.ff(self.norm2(h))


def _heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    return x.unflatten(-1, (heads, -1)).transpose(1, 2)


def _unheads(x: torch.Tensor) -> torch.Tensor:
    return x.transpose(1, 2).flatten(2)


class RouteNet(nn.Module):
    def __init__(self, d_model: int = 128, layers: int = 3, heads: int = 8, split: bool = False) -> None:
        super().__init__()
        self.config = {"d_model": d_model, "layers": layers, "heads": heads, "split": split}
        self.split = split
        self.heads = heads
        self.depot_in = nn.Linear(2, d_model)
        self.customer_in = nn.Linear(2 + 1 + TOTALS, d_model)  # position, distance from depot, box totals
        self.encoder = nn.Sequential(*[EncoderLayer(d_model, heads) for _ in range(layers)], nn.LayerNorm(d_model))
        self.keys = nn.Linear(d_model, 3 * d_model, bias=False)
        self.context = nn.Linear(2 * d_model + TOTALS + 2, d_model)
        self.mix = nn.Linear(d_model, d_model)
        self.pair = nn.Sequential(nn.Linear(PAIR_FEATS + SPLIT_FEATS * split, 32), nn.GELU(), nn.Linear(32, 1))

    def start_from(self, weights: dict[str, torch.Tensor]) -> None:
        """Load another model's weights. A splitting model can start from one that can't split: its
        three extra inputs then begin with weight 0, so at first it scores stops the same way."""
        weights, first = dict(weights), "pair.0.weight"
        extra = self.pair[0].in_features - weights[first].shape[1]
        if extra:
            weights[first] = F.pad(weights[first], (0, extra))
        self.load_state_dict(weights)

    def encode(self, batch: InstanceBatch) -> "Encoded":
        xy = batch.xy / GRID
        dist = torch.cdist(xy, xy) if batch.dist is None else (batch.dist / GRID).float()  # table (stage 5d)
        customers = torch.cat([xy[:, 1:], dist[:, 1:, :1], batch.totals[:, 1:]], -1)
        h = self.encoder(torch.cat([self.depot_in(xy[:, :1]), self.customer_in(customers)], 1))
        k, v, pointer = self.keys(h).chunk(3, -1)
        return Encoded(h, h.mean(1, keepdim=True), _heads(k, self.heads), _heads(v, self.heads), pointer, dist)

    def scores(self, enc: "Encoded", sim: RouteSimulator, fit: MLPCheck) -> torch.Tensor:
        """Log-probability of every next stop, [B, K, N+1]; -inf where not allowed."""
        batch, allowed = sim.batch, sim.allowed()
        b, at = sim._b, sim.position
        loaded = (sim.load_count > 0).float()
        left = (~sim.served).float().mean(-1)
        context = self.context(torch.cat([enc.nodes[b, at], enc.mean.expand(-1, sim.K, -1), sim.totals,
                                          loaded[..., None], left[..., None]], -1))
        look = F.scaled_dot_product_attention(_heads(context, self.heads), enc.k, enc.v, attn_mask=allowed[:, None])
        query = context + self.mix(_unheads(look))
        score = CLIP * torch.tanh(query @ enc.pointer.transpose(1, 2) / query.shape[-1] ** 0.5)

        with torch.no_grad():
            waiting = sim.left_totals if self.split else batch.totals[:, None]
            p_fit = fit.prob_of(add_totals(sim.totals[:, :, None], waiting))
            here, home = enc.dist[b, at], enc.dist[:, 0][:, None].expand(-1, sim.K, -1)  # to each stop; stop to depot
            back = home.gather(-1, at[..., None]).expand_as(here)                        # from here to the depot
            pair = [here, home, back, p_fit, loaded[..., None].expand_as(here)]
            if self.split:
                volume = waiting[..., 0]
                pair += [volume, volume / batch.volume[:, None].clamp(min=1e-6), sim.totals[..., :1].expand_as(here)]
            pair = torch.stack(pair, -1)
        score = score + self.pair(pair).squeeze(-1)
        return torch.log_softmax(score.masked_fill(~allowed, -torch.inf), -1)


@dataclass
class Encoded:
    nodes: torch.Tensor    # [B, N+1, d]
    mean: torch.Tensor     # [B, 1, d]
    k: torch.Tensor        # [B, heads, N+1, d/heads]
    v: torch.Tensor
    pointer: torch.Tensor  # [B, N+1, d]
    dist: torch.Tensor     # [B, N+1, N+1], grid units / GRID


def build_routes(model: RouteNet, batch: InstanceBatch, check: LoadCheck, fit: MLPCheck,
                 greedy: bool, generator: torch.Generator | None = None) -> tuple[RouteSimulator, torch.Tensor]:
    """Solve each instance N times, the k-th time starting with customer k.

    A model made with split=True may split orders; it needs one of the Split checks.
    `check` decides what really fits; `fit` is only the tiny network behind the P(fit) input.
    greedy: always take the most likely stop; otherwise sample, with `generator` if given. Returns the
    finished simulator and the log-probability of each rollout's choices [B, N] (the forced first stop isn't counted).
    """
    sim = (SplitSimulator if model.split else RouteSimulator)(batch, batch.N, check)
    enc = model.encode(batch)
    total = torch.zeros((batch.B, batch.N), device=batch.device)
    sim.step(torch.arange(1, batch.N + 1, device=batch.device).expand(batch.B, -1))
    while not sim.finished.all():
        logp = model.scores(enc, sim, fit)
        if greedy:
            action = logp.argmax(-1)
        else:
            action = torch.multinomial(logp.detach().exp().flatten(0, 1), 1, generator=generator).view(batch.B, batch.N)
        total = total + logp.gather(-1, action[..., None]).squeeze(-1)
        with torch.no_grad():
            sim.step(action)
    return sim, total


# --- goals (stage 5d) ------------------------------------------------------------------------------

GOALS = ("distance", "trucks")


def round_trips(batch: InstanceBatch) -> torch.Tensor:
    """[B]: each problem's distance if every customer had a truck of its own. With straight lines (or any
    table that keeps the triangle inequality) no plan is longer, so distance / round_trips is below 1."""
    if batch.dist is not None:
        home = batch.dist[:, 0, 1:]
    else:
        home = (batch.xy[:, 1:].double() - batch.xy[:, :1].double()).norm(dim=-1)
    return 2 * home.sum(-1)


def plan_cost(sim: RouteSimulator, goal: str = "distance", distance_weight: float = 1.0) -> torch.Tensor:
    """[B, K]: the cost of every rollout's plan, lower is better. "distance": its length, as in stages 2-4.
    "trucks": its trucks plus its length as a share of round_trips, so one truck fewer always counts for
    more than any distance (the published goal: fewest trucks, then distance). A distance_weight above 1
    counts the share that many times, for training only: a big detour can then outweigh a truck."""
    if goal == "distance":
        return sim.distance
    if goal == "trucks":
        return sim.trucks.double() + distance_weight * sim.distance / round_trips(sim.batch)[:, None]
    raise ValueError(f"Unknown goal {goal!r}; choose from {', '.join(GOALS)}")
