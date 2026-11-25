"""Sequence encoders for RUL regression (O5.3).

Every model maps a window [B, W, F] to an embedding [B, D] (``encode``) and a
RUL estimate [B] (``forward``). The embedding is the interface the later
multimodal fusion uses: a sensor-history vector next to vision features.

* ``lstm``         2-layer LSTM, last hidden state
* ``tcn``          temporal CNN: residual blocks of dilated *causal* 1-D
                   convolutions (dilation 1, 2, 4, 8), receptive field >= W
* ``transformer``  pre-LN Transformer encoder with learned positional
                   embedding and a [CLS]-style learned query via mean pooling
* ``ridge``        not a torch model: closed-form ridge regression on the
                   flattened window (sanity baseline, see scripts/run_rul.py)
"""
from __future__ import annotations

import torch
import torch.nn as nn


class RULModel(nn.Module):
    embed_dim: int

    def encode(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x)).squeeze(-1)


class LSTMRegressor(RULModel):
    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, layers, batch_first=True, dropout=dropout)
        self.embed_dim = hidden
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden, 1))

    def encode(self, x):
        out, _ = self.lstm(x)
        return out[:, -1]


class _CausalBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, kernel: int, dropout: float):
        super().__init__()
        self.pad = (kernel - 1) * dilation
        self.conv1 = nn.Conv1d(ch, ch, kernel, dilation=dilation)
        self.conv2 = nn.Conv1d(ch, ch, kernel, dilation=dilation)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.norm = nn.BatchNorm1d(ch)

    def forward(self, x):
        h = self.conv1(nn.functional.pad(x, (self.pad, 0)))
        h = self.drop(self.act(h))
        h = self.conv2(nn.functional.pad(h, (self.pad, 0)))
        return self.norm(self.act(h + x))


class TCNRegressor(RULModel):
    def __init__(self, n_features: int, channels: int = 64, kernel: int = 3,
                 dilations: tuple[int, ...] = (1, 2, 4, 8), dropout: float = 0.2):
        super().__init__()
        self.inp = nn.Conv1d(n_features, channels, 1)
        self.blocks = nn.Sequential(*[_CausalBlock(channels, d, kernel, dropout) for d in dilations])
        self.embed_dim = channels
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(channels, 1))
        self.receptive_field = 1 + 2 * (kernel - 1) * sum(dilations)

    def encode(self, x):
        h = self.blocks(self.inp(x.transpose(1, 2)))     # [B, C, W]
        return h[:, :, -1]                               # causal: last step sees the whole window


class TransformerRegressor(RULModel):
    def __init__(self, n_features: int, d_model: int = 64, heads: int = 4, layers: int = 2,
                 window: int = 30, dropout: float = 0.1, pool: str = "mean"):
        super().__init__()
        if pool not in ("mean", "last"):
            raise ValueError("pool must be 'mean' or 'last'")
        self.pool = pool
        self.inp = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.zeros(1, window, d_model))
        nn.init.trunc_normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, 4 * d_model, dropout, batch_first=True,
                                           norm_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.embed_dim = d_model
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, 1))

    def encode(self, x):
        h = self.inp(x) + self.pos[:, : x.shape[1]]
        h = self.norm(self.encoder(h))
        return h[:, -1] if self.pool == "last" else h.mean(1)


def build_rul_model(name: str, n_features: int, window: int, **kw) -> RULModel:
    if name == "lstm":
        return LSTMRegressor(n_features, **kw)
    if name == "tcn":
        return TCNRegressor(n_features, **kw)
    if name == "transformer":
        return TransformerRegressor(n_features, window=window, **kw)
    raise ValueError(f"unknown model {name}")
