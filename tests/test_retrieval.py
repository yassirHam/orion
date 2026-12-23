"""Tests for ORION Months 1 & 3 — Retrieval metrics, retrievers, and calibrated fusion."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.kg.builder import build_industrial_kg  # noqa: E402
from orion.retrieval.fusion import (  # noqa: E402
    CalibratedScoreFusion,
    naive_average_fusion,
    rank_from_scores,
    reciprocal_rank_fusion,
)
from orion.retrieval.metrics import (  # noqa: E402
    average_precision,
    mrr,
    ndcg_at_k,
    paired_bootstrap_ir,
    recall_at_k,
)
from orion.retrieval.retrievers import BM25Retriever, DenseRetriever, GraphRetriever  # noqa: E402


def test_ir_metrics_exact_values():
    ranked = ["d1", "d2", "d3", "d4"]
    rel = {"d2", "d4"}
    assert mrr(ranked, rel) == pytest.approx(0.5)
    assert recall_at_k(ranked, rel, k=2) == pytest.approx(0.5)
    assert recall_at_k(ranked, rel, k=4) == pytest.approx(1.0)
    assert 0.0 < ndcg_at_k(ranked, rel, k=4) < 1.0
    assert average_precision(ranked, rel) == pytest.approx(0.5 * (1 / 2 + 2 / 4))


def test_calibrated_fusion_handles_scale_mismatch_better_than_naive():
    # Retriever A has huge noisy scale [0..1000]; Retriever B has small clean signal [0..1]
    val_scores = [
        {
            "noisy_big": {"d1": 900.0, "d2": 100.0, "d3": 500.0},
            "clean_small": {"d1": 0.1, "d2": 0.9, "d3": 0.2},
        },
        {
            "noisy_big": {"d1": 100.0, "d2": 900.0, "d3": 500.0},
            "clean_small": {"d1": 0.9, "d2": 0.1, "d3": 0.2},
        },
    ]
    val_rels = [{"d2"}, {"d1"}]
    cal = CalibratedScoreFusion(mode="z_weighted").fit(val_scores, val_rels, grid_step=0.25)
    assert cal.weights["clean_small"] > cal.weights["noisy_big"]

    test_q = {
        "noisy_big": {"d1": 1000.0, "d2": 0.0, "d3": 400.0},
        "clean_small": {"d1": 0.1, "d2": 0.95, "d3": 0.2},
    }
    assert rank_from_scores(naive_average_fusion(test_q))[0] == "d1"  # fooled by scale
    assert rank_from_scores(cal.fuse(test_q))[0] == "d2"              # calibrated wins


def test_rrf_and_retrievers_on_industrial_corpus():
    corpus = build_industrial_kg(seed=0, n_incidents_per_fault=8)
    bm25 = BM25Retriever().fit(corpus.documents, corpus.store)
    dense = DenseRetriever(dim=32, seed=0).fit(corpus.documents, corpus.store)
    kg = GraphRetriever().fit(corpus.documents, corpus.store)

    q = corpus.queries[0]
    s_bm25 = bm25.score(q.query)
    s_dense = dense.score(q.query)
    s_kg = kg.score(q.query)
    fused = reciprocal_rank_fusion({"bm25": s_bm25, "dense": s_dense, "kg": s_kg})
    top5 = rank_from_scores(fused)[:5]
    assert any(d in set(q.relevant_doc_ids) for d in top5)


def test_paired_bootstrap_detects_gain():
    a = [0.9, 0.85, 0.92, 0.88, 0.95, 0.91]
    b = [0.5, 0.55, 0.48, 0.52, 0.60, 0.50]
    res = paired_bootstrap_ir(a, b, n_boot=300, seed=0)
    assert res["diff"] > 0.3 and res["ci95"][0] > 0 and res["p_le_0"] < 0.01
