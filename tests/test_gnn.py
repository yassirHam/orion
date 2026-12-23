"""Tests for ORION Month 2 — PyTorch Geometric GNN models and leak-free splits."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.gnn.dataset import build_pyg_dataset  # noqa: E402
from orion.gnn.models import build_gnn_model  # noqa: E402
from orion.gnn.train import train_gnn_experiment  # noqa: E402
from orion.kg.builder import build_industrial_kg  # noqa: E402


def test_gnn_dataset_has_no_split_overlap_or_target_edge_leakage():
    corpus = build_industrial_kg(seed=0, n_incidents_per_fault=10)
    bundle = build_pyg_dataset(corpus.store, fault_classes=corpus.fault_modes, seed=0)
    d = bundle.data

    # Masks must be strictly disjoint
    assert not (d.train_mask & d.val_mask).any()
    assert not (d.train_mask & d.test_mask).any()
    assert not (d.val_mask & d.test_mask).any()

    # No Incident -> FaultMode or Incident -> Procedure edge may exist in message-passing edge_index
    inc_set = {bundle.node_to_idx[n.node_id] for n in corpus.store.all_nodes("Incident")}
    target_set = {
        bundle.node_to_idx[n.node_id]
        for n in corpus.store.all_nodes()
        if n.node_type in {"FaultMode", "Procedure"}
    }
    ei = d.edge_index
    for i in range(ei.size(1)):
        u, v = int(ei[0, i]), int(ei[1, i])
        assert not ((u in inc_set and v in target_set) or (v in inc_set and u in target_set)), (
            "Leakage detected: Incident connected directly to FaultMode/Procedure in message passing!"
        )

    # Link prediction val/test positive edges must NOT appear in lp_train_edge_index
    train_pairs = {(int(bundle.lp_train_edge_index[0, i]), int(bundle.lp_train_edge_index[1, i])) for i in range(bundle.lp_train_edge_index.size(1))}
    for edges in (bundle.lp_val_pos, bundle.lp_test_pos):
        for i in range(edges.size(1)):
            pair = (int(edges[0, i]), int(edges[1, i]))
            assert pair not in train_pairs and (pair[1], pair[0]) not in train_pairs


def test_all_gnn_architectures_forward_and_encode():
    corpus = build_industrial_kg(seed=0, n_incidents_per_fault=8)
    bundle = build_pyg_dataset(corpus.store, fault_classes=corpus.fault_modes, seed=0)
    for arch in ("mlp", "gcn", "graphsage", "rgcn", "gat"):
        model = build_gnn_model(arch, in_dim=bundle.data.x.size(1), num_classes=len(corpus.fault_modes), hidden_dim=32, emb_dim=16)
        z = model.encode(bundle.data.x, bundle.data.edge_index, edge_type=bundle.data.edge_type)
        logits = model(bundle.data.x, bundle.data.edge_index, edge_type=bundle.data.edge_type)
        assert z.shape == (bundle.data.num_nodes, 16)
        assert logits.shape == (bundle.data.num_nodes, len(corpus.fault_modes))
        assert torch.isfinite(z).all()


def test_gat_attention_explainability_and_mc_dropout_uncertainty():
    from orion.gnn.train import mc_dropout_uncertainty

    corpus = build_industrial_kg(seed=0, n_incidents_per_fault=10)
    bundle = build_pyg_dataset(corpus.store, fault_classes=corpus.fault_modes, seed=0)
    model, metrics, _ = train_gnn_experiment("gat", bundle, seed=0, hidden_dim=32, emb_dim=32, epochs=35)
    assert "test_entropy" in metrics and metrics["test_entropy"] >= 0.0
    unc = mc_dropout_uncertainty(model, bundle, bundle.data.test_mask, n_samples=10)
    assert 0.0 <= unc["mean_confidence"] <= 1.0
    inc_idx = int(torch.where(bundle.data.test_mask)[0][0].item())
    top_edges = model.explain_attention(bundle.data.x, bundle.data.edge_index, target_node_idx=inc_idx, top_k=3)
    assert len(top_edges) >= 1 and all(w >= 0.0 for _, _, w in top_edges)


def test_graphsage_trains_and_beats_chance():
    corpus = build_industrial_kg(seed=0, n_incidents_per_fault=12)
    bundle = build_pyg_dataset(corpus.store, fault_classes=corpus.fault_modes, seed=0)
    _, metrics, embs = train_gnn_experiment("graphsage", bundle, seed=0, hidden_dim=32, emb_dim=32, epochs=50)
    assert metrics["test_accuracy"] > 0.70
    assert metrics["test_lp_auroc"] > 0.70
    assert len(embs) == bundle.data.num_nodes
