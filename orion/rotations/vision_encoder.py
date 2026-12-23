"""Jalal Rotation 1 — Train an industrial Vision Encoder with supervised contrastive loss.

PDF Repartition (Page 2): "J Jalal — Rotation : entraîne un encodeur vision et une
politique RL simple."

Trains a compact residual CNN encoder on ORION's synthetic MVTec-layout dataset
(``orion.synth_data``), exposing ``encode(x) -> [B, 64]`` L2-normalized visual
embeddings suitable for multimodal fusion with C-MAPSS RUL and GNN node embeddings.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, roc_auc_score
from torch.utils.data import DataLoader

from orion.data import (
    AnomalyDataset,
    assert_no_leakage,
    deterministic_split,
    discover_samples,
)
from orion.reproducibility import set_seed


class _ResBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.skip = (
            nn.Sequential(nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm2d(out_ch))
            if (stride != 1 or in_ch != out_ch)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)))
        h = self.bn2(self.conv2(h))
        return F.relu(h + self.skip(x))


class IndustrialVisionEncoder(nn.Module):
    """Lightweight residual vision encoder producing 64-d L2-normalized embeddings."""

    def __init__(self, emb_dim: int = 64, num_classes: int = 2) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
        )
        self.layer1 = _ResBlock(16, 32, stride=2)
        self.layer2 = _ResBlock(32, 64, stride=2)
        self.layer3 = _ResBlock(64, 96, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Sequential(
            nn.Linear(96, emb_dim),
            nn.LayerNorm(emb_dim),
        )
        self.head = nn.Linear(emb_dim, num_classes)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.pool(h).flatten(1)
        z = self.proj(h)
        return F.normalize(z, p=2, dim=-1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x)
        return self.head(z), z


def supcon_loss(z: torch.Tensor, labels: torch.Tensor, temperature: float = 0.2) -> torch.Tensor:
    """Supervised contrastive loss (Khosla et al., NeurIPS 2020) over a mini-batch."""
    n = z.size(0)
    if n < 2:
        return torch.tensor(0.0, device=z.device)
    sim = (z @ z.T) / temperature
    mask_self = torch.eye(n, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(mask_self, -1e9)
    pos_mask = (labels.unsqueeze(0) == labels.unsqueeze(1)) & (~mask_self)
    has_pos = pos_mask.any(dim=1)
    if not has_pos.any():
        return torch.tensor(0.0, device=z.device)
    log_prob = sim - torch.logsumexp(sim, dim=1, keepdim=True)
    mean_log_pos = (log_prob * pos_mask.float()).sum(dim=1) / pos_mask.float().sum(dim=1).clamp_min(1.0)
    return -mean_log_pos[has_pos].mean()


@torch.no_grad()
def _extract_embeddings(
    model: IndustrialVisionEncoder, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    embs, probs, ys = [], [], []
    for x, y in loader:
        logits, z = model(x.to(device))
        p = F.softmax(logits, dim=-1)[:, 1].cpu().numpy()
        embs.append(z.cpu().numpy())
        probs.append(p)
        ys.append(y.numpy())
    return np.vstack(embs), np.concatenate(probs), np.concatenate(ys)


def train_vision_encoder_rotation(
    data_root: str | Path,
    category: str = "synthetic_widget",
    seed: int = 0,
    image_size: int = 64,
    epochs: int = 12,
    batch_size: int = 32,
    lr: float = 1e-3,
    emb_dim: int = 64,
    supcon_weight: float = 0.5,
) -> tuple[IndustrialVisionEncoder, dict[str, Any]]:
    """Train & evaluate the vision encoder on synthetic MVTec-layout data."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_good, test_pool = discover_samples(str(data_root), category)
    # Stratified split of labelled pool into train_sup / val / test with zero overlap
    dev_pool, test_samples = deterministic_split(test_pool, val_fraction=0.40, seed=seed)
    tr_def_pool, val_samples = deterministic_split(dev_pool, val_fraction=0.33, seed=seed + 1)
    train_samples = train_good + tr_def_pool
    assert_no_leakage(train_samples, val_samples, test_samples)

    train_ds = AnomalyDataset(train_samples, image_size=image_size, train=True)
    val_ds = AnomalyDataset(val_samples, image_size=image_size, train=False)
    test_ds = AnomalyDataset(test_samples, image_size=image_size, train=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    model = IndustrialVisionEncoder(emb_dim=emb_dim, num_classes=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_auc = -1.0
    best_state = copy.deepcopy(model.state_dict())

    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            logits, z = model(x)
            loss = F.cross_entropy(logits, y) + supcon_weight * supcon_loss(z, y)
            loss.backward()
            opt.step()

        _, val_probs, val_y = _extract_embeddings(model, val_loader, device)
        val_auc = float(roc_auc_score(val_y, val_probs)) if len(set(val_y)) == 2 else 0.5
        if val_auc > best_val_auc:
            best_val_auc = val_auc
            best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    tr_emb, _, tr_y = _extract_embeddings(model, train_loader, device)
    val_emb, val_probs, val_y = _extract_embeddings(model, val_loader, device)
    te_emb, te_probs, te_y = _extract_embeddings(model, test_loader, device)

    # Select binary threshold on validation set only
    best_thr, best_vf1 = 0.5, -1.0
    for thr in np.linspace(0.1, 0.9, 17):
        vf1 = float(f1_score(val_y, (val_probs >= thr).astype(int), zero_division=0))
        if vf1 > best_vf1:
            best_vf1, best_thr = vf1, float(thr)

    # k-NN normal-manifold cosine distance (k=5 nearest normal training embeddings)
    # Unlike a single centroid mean, k-NN handles rotated/multi-modal normal objects (e.g. MVTec screw).
    normal_bank = tr_emb[tr_y == 0]
    sims = te_emb @ normal_bank.T
    k_nn = min(5, normal_bank.shape[0])
    top_k_sims = np.sort(sims, axis=1)[:, -k_nn:].mean(axis=1)
    emb_anomaly = 1.0 - top_k_sims

    te_preds = (te_probs >= best_thr).astype(int)
    metrics = {
        "params": sum(p.numel() for p in model.parameters()),
        "emb_dim": emb_dim,
        "val_auroc": float(roc_auc_score(val_y, val_probs)),
        "test_auroc": float(roc_auc_score(te_y, te_probs)),
        "test_f1": float(f1_score(te_y, te_preds, zero_division=0)),
        "emb_proto_auroc": float(roc_auc_score(te_y, emb_anomaly)),
        "val_threshold": best_thr,
    }
    return model.cpu(), metrics
