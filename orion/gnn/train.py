"""Seeded training & evaluation loops for node classification and link prediction."""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

from orion.reproducibility import set_seed
from .dataset import GraphDatasetBundle
from .models import _BaseGraphModel, build_gnn_model


@torch.no_grad()
def evaluate_node_classification(
    model: _BaseGraphModel,
    bundle: GraphDatasetBundle,
    mask: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    device = next(model.parameters()).device
    data = bundle.data
    logits = model(data.x.to(device), data.edge_index.to(device), edge_type=data.edge_type.to(device))
    m = mask.to(device)
    probs = F.softmax(logits[m], dim=-1).cpu().numpy()
    preds = probs.argmax(axis=1)
    y_true = data.y.to(device)[m].cpu().numpy()
    acc = float((preds == y_true).mean())
    macro_f1 = float(f1_score(y_true, preds, average="macro", zero_division=0))
    try:
        auroc = float(roc_auc_score(y_true, probs, multi_class="ovr", average="macro"))
    except ValueError:
        auroc = 0.0
    return {"accuracy": acc, "macro_f1": macro_f1, "auroc": auroc}


@torch.no_grad()
def evaluate_link_prediction(
    model: _BaseGraphModel,
    bundle: GraphDatasetBundle,
    pos_edges: torch.Tensor,
    neg_edges: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    device = next(model.parameters()).device
    z = model.encode(
        bundle.data.x.to(device),
        bundle.lp_train_edge_index.to(device),
        edge_type=bundle.data.edge_type.to(device),
    )
    if pos_edges.size(1) == 0 or neg_edges.size(1) == 0:
        return {"lp_auroc": 0.0, "lp_ap": 0.0}
    edges = torch.cat([pos_edges.to(device), neg_edges.to(device)], dim=1)
    scores = torch.sigmoid(model.predict_links(z, edges)).cpu().numpy()
    labels = np.concatenate([np.ones(pos_edges.size(1)), np.zeros(neg_edges.size(1))])
    return {
        "lp_auroc": float(roc_auc_score(labels, scores)),
        "lp_ap": float(average_precision_score(labels, scores)),
    }


@torch.no_grad()
def mc_dropout_uncertainty(
    model: _BaseGraphModel,
    bundle: GraphDatasetBundle,
    mask: torch.Tensor,
    n_samples: int = 20,
) -> dict[str, float]:
    """Estimate epistemic uncertainty via MC-Dropout predictive entropy (Gal & Ghahramani, 2016)."""
    device = next(model.parameters()).device
    x = bundle.data.x.to(device)
    ei = bundle.data.edge_index.to(device)
    et = bundle.data.edge_type.to(device)
    m = mask.to(device)
    model.train()
    probs_runs = []
    for _ in range(n_samples):
        logits = model(x, ei, edge_type=et)
        probs_runs.append(F.softmax(logits[m], dim=-1).cpu().numpy())
    model.eval()
    stack = np.stack(probs_runs, axis=0)
    mean_p = stack.mean(axis=0)
    entropy = -np.sum(mean_p * np.log(np.clip(mean_p, 1e-12, 1.0)), axis=-1)
    max_conf = mean_p.max(axis=-1)
    y_true = bundle.data.y.to(device)[m].cpu().numpy()
    correct = (mean_p.argmax(axis=-1) == y_true)
    return {
        "mean_entropy": float(entropy.mean()),
        "mean_confidence": float(max_conf.mean()),
        "correct_entropy": float(entropy[correct].mean()) if correct.any() else 0.0,
        "wrong_entropy": float(entropy[~correct].mean()) if (~correct).any() else 0.0,
    }


def _sample_train_neg_edges(
    pos_edges: torch.Tensor,
    proc_indices: list[int],
    rng: np.random.Generator,
) -> torch.Tensor:
    pos_set = {(int(pos_edges[0, i]), int(pos_edges[1, i])) for i in range(pos_edges.size(1))}
    negs = []
    for i in range(pos_edges.size(1)):
        u = int(pos_edges[0, i])
        cands = [p for p in proc_indices if (u, p) not in pos_set]
        if cands:
            negs.append((u, int(rng.choice(cands))))
    if not negs:
        return torch.zeros((2, 0), dtype=torch.long)
    return torch.tensor([[u for u, _ in negs], [v for _, v in negs]], dtype=torch.long)


def train_gnn_experiment(
    arch: str,
    bundle: GraphDatasetBundle,
    seed: int = 0,
    hidden_dim: int = 64,
    emb_dim: int = 64,
    dropout: float = 0.2,
    lr: float = 1e-2,
    weight_decay: float = 5e-4,
    epochs: int = 120,
    patience: int = 25,
    lp_weight: float = 0.5,
) -> tuple[_BaseGraphModel, dict[str, Any], dict[str, np.ndarray]]:
    """Train a joint node-classification + link-prediction GNN with val early stopping.

    Returns ``(best_model, metrics_dict, node_embeddings_dict)``.
    """
    set_seed(seed)
    rng = np.random.default_rng(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = bundle.data.to(device)
    lp_train_ei = bundle.lp_train_edge_index.to(device)
    lp_tr_pos = bundle.lp_train_pos.to(device)
    lp_va_pos = bundle.lp_val_pos.to(device)
    lp_va_neg = bundle.lp_val_neg.to(device)
    lp_te_pos = bundle.lp_test_pos.to(device)
    lp_te_neg = bundle.lp_test_neg.to(device)

    proc_indices = sorted({int(v) for v in bundle.lp_train_pos[1].tolist()} | {int(v) for v in bundle.lp_val_pos[1].tolist()} | {int(v) for v in bundle.lp_test_pos[1].tolist()})

    model = build_gnn_model(
        arch=arch,
        in_dim=data.x.size(1),
        num_classes=len(bundle.fault_classes),
        hidden_dim=hidden_dim,
        emb_dim=emb_dim,
        dropout=dropout,
    ).to(device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    best_val_score = -1.0
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()

        # Task 1: Node classification on training Incident nodes
        logits = model(data.x, data.edge_index, edge_type=data.edge_type)
        loss_nc = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])

        # Task 2: Link prediction on training Incident -> Procedure edges
        loss_lp = torch.tensor(0.0, device=device)
        if lp_tr_pos.size(1) > 0 and proc_indices:
            z = model.encode(data.x, lp_train_ei, edge_type=data.edge_type)
            neg_tr = _sample_train_neg_edges(bundle.lp_train_pos, proc_indices, rng).to(device)
            lp_edges = torch.cat([lp_tr_pos, neg_tr], dim=1)
            lp_labels = torch.cat([
                torch.ones(lp_tr_pos.size(1), device=device),
                torch.zeros(neg_tr.size(1), device=device),
            ])
            lp_logits = model.predict_links(z, lp_edges)
            loss_lp = F.binary_cross_entropy_with_logits(lp_logits, lp_labels)

        loss = loss_nc + lp_weight * loss_lp
        loss.backward()
        opt.step()

        # Validation selection (never touches test)
        val_nc = evaluate_node_classification(model, bundle, data.val_mask)
        val_lp = evaluate_link_prediction(model, bundle, lp_va_pos, lp_va_neg)
        val_combo = 0.5 * val_nc["macro_f1"] + 0.5 * val_lp["lp_auroc"]
        if val_combo > best_val_score + 1e-5:
            best_val_score = val_combo
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
            if stale >= patience:
                break

    model.load_state_dict(best_state)
    val_nc = evaluate_node_classification(model, bundle, data.val_mask)
    test_nc = evaluate_node_classification(model, bundle, data.test_mask)
    val_lp = evaluate_link_prediction(model, bundle, lp_va_pos, lp_va_neg)
    test_lp = evaluate_link_prediction(model, bundle, lp_te_pos, lp_te_neg)

    model.eval()
    with torch.no_grad():
        z_all = model.encode(data.x, data.edge_index, edge_type=data.edge_type).cpu().numpy()
    unc = mc_dropout_uncertainty(model, bundle, data.test_mask, n_samples=15)
    node_embs = {nid: z_all[i] for i, nid in enumerate(bundle.node_ids)}

    # Keep model on CPU for portability
    model = model.cpu()
    bundle.data = bundle.data.cpu()
    metrics = {
        "arch": arch,
        "params": sum(p.numel() for p in model.parameters()),
        "best_epoch": best_epoch,
        "val_accuracy": val_nc["accuracy"],
        "val_macro_f1": val_nc["macro_f1"],
        "val_lp_auroc": val_lp["lp_auroc"],
        "test_accuracy": test_nc["accuracy"],
        "test_macro_f1": test_nc["macro_f1"],
        "test_auroc": test_nc["auroc"],
        "test_lp_auroc": test_lp["lp_auroc"],
        "test_lp_ap": test_lp["lp_ap"],
        "test_entropy": unc["mean_entropy"],
        "test_confidence": unc["mean_confidence"],
    }
    return model, metrics, node_embs
