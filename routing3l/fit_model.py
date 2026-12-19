"""The neural fit predictor: P(these boxes fit in one truck) for every prefix of a route.

Design (chosen for how the GA will use it, "predict the limit"):
  * The input is one truck's boxes in route order. Each box is a token described by its
    sides sorted largest-first (as fractions of the truck's sorted sides, so the packer's
    6 rotations don't matter), its volume and its three face areas.
  * A small Transformer encoder with a *causal* mask: box t can only look at boxes 0..t.
    So the output at the last box of customer k describes exactly the route "first k
    customers", and one forward pass scores every prefix of the route at once.
  * Before the final layers each position also gets 10 running totals (volume so far,
    largest sides so far, ...), the same kind of numbers the 14-feature logistic model uses.
    The network starts from what the simple rule knows and learns what it misses.

Training data is regrouped from rows (one row per prefix) into trucks: each truck is its
longest stored prefix, with a label at the last box of every stored prefix.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from routing3l.fit_features import TRUCK

BOX_FEATS = 7
CUM_FEATS = 10


def box_tokens(dims: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """dims [B, T, 3] in mm (zero rows = padding) -> per-box features [B, T, 7], running totals [B, T, 10]."""
    truck = torch.as_tensor(TRUCK.copy(), dtype=torch.float32, device=dims.device)
    d = torch.sort(dims.float(), dim=-1, descending=True).values / truck
    mask = (dims[..., 0] > 0).float()
    a, b, c = d[..., 0], d[..., 1], d[..., 2]
    vol, ab, bc, ac = a * b * c, a * b, b * c, a * c
    tok = torch.stack([a, b, c, vol, ab, bc, ac], dim=-1) * mask.unsqueeze(-1)
    cvol = torch.cumsum(vol * mask, 1)
    n = torch.cumsum(mask, 1)
    cum = torch.stack([
        cvol, cvol ** 2, n / 50.0,
        torch.cummax(a * mask, 1).values, torch.cummax(b * mask, 1).values, torch.cummax(c * mask, 1).values,
        torch.cumsum((b > 0.5).float() * mask, 1) / 10.0,
        torch.cumsum((c > 1 / 3).float() * mask, 1) / 10.0,
        torch.cumsum(ab * mask, 1), torch.cumsum(bc * mask, 1),
    ], dim=-1)
    return tok, cum


class FitNet(nn.Module):
    def __init__(self, d_model: int = 128, layers: int = 4, heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        self.embed = nn.Linear(BOX_FEATS, d_model)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(nn.Linear(d_model + CUM_FEATS, 128), nn.GELU(), nn.Linear(128, 64), nn.GELU(),
                                  nn.Linear(64, 1))

    def forward(self, dims: torch.Tensor) -> torch.Tensor:
        """dims [B, T, 3] -> logit of P(prefix ending at box t fits) [B, T]."""
        tok, cum = box_tokens(dims)
        T = dims.shape[1]
        causal = nn.Transformer.generate_square_subsequent_mask(T, device=dims.device)
        h = self.norm(self.encoder(self.embed(tok), mask=causal, is_causal=True))
        return self.head(torch.cat([h, cum], dim=-1)).squeeze(-1)


def trucks_from_rows(data: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Regroup prefix rows into trucks.

    Returns dims [K, MAX, 3] (the truck's longest prefix), target [K, MAX] (1 fits, 0 not,
    -1 no label at that box) and row [K, MAX] (dataset row whose answer sits at that box, -1 none).
    """
    ncust, nbox, label, dims = data["ncust"], data["nbox"], data["label"], data["dims"]
    starts = np.flatnonzero(ncust == 2)
    ends = np.append(starts[1:], len(ncust))
    K, M = len(starts), dims.shape[1]
    out_dims = np.zeros((K, M, 3), dtype=np.int16)
    target = np.full((K, M), -1, dtype=np.int8)
    row = np.full((K, M), -1, dtype=np.int64)
    for k, (s, e) in enumerate(zip(starts, ends)):
        longest = s + int(np.argmax(nbox[s:e]))
        out_dims[k] = dims[longest]
        for i in range(s, e):
            n = int(nbox[i])
            if not np.array_equal(dims[i, :n], dims[longest, :n]):
                raise ValueError(f"row {i} is not a prefix of its truck's longest route")
            target[k, n - 1] = int(label[i])
            row[k, n - 1] = i
    return {"dims": out_dims, "target": target, "row": row}


@torch.no_grad()
def predict_rows(model: FitNet, trucks: dict[str, np.ndarray], n_rows: int, device: str, batch: int = 512) -> np.ndarray:
    """P(fit) for every dataset row, read from the truck-level forward passes."""
    model.eval()
    p = np.full(n_rows, np.nan)
    for s in range(0, len(trucks["dims"]), batch):
        dims = torch.as_tensor(trucks["dims"][s:s + batch], device=device)
        T = int((dims[..., 0] > 0).sum(1).max())
        prob = torch.sigmoid(model(dims[:, :T])).cpu().numpy()
        rows = trucks["row"][s:s + batch, :T]
        sel = rows >= 0
        p[rows[sel]] = prob[sel]
    return p
