"""Tests for ORION Month 2 — Graph RAG grounded diagnosis and ablation."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.gnn.dataset import build_pyg_dataset  # noqa: E402
from orion.gnn.train import train_gnn_experiment  # noqa: E402
from orion.graphrag.pipeline import GraphRAGPipeline, evaluate_graphrag_modes  # noqa: E402
from orion.kg.builder import build_industrial_kg  # noqa: E402


def test_graphrag_produces_grounded_report_with_causal_paths():
    corpus = build_industrial_kg(seed=0, n_incidents_per_fault=10)
    bundle = build_pyg_dataset(corpus.store, fault_classes=corpus.fault_modes, seed=0)
    _, _, embs = train_gnn_experiment("graphsage", bundle, seed=0, hidden_dim=32, emb_dim=32, epochs=40)

    pipe = GraphRAGPipeline(corpus.store, corpus.documents, node_embeddings=embs, seed=0)
    rep = pipe.diagnose(
        "On C-MAPSS Turbofan Unit with T30 HPC Outlet Temperature rise, trace root cause to maintenance action.",
        mode="graphrag_gnn",
        vision_score=0.91,
        rul_cycles=32.5,
    )
    assert rep.predicted_fault_mode == "fault_hpc_degradation"
    assert rep.recommended_procedure == "proc_borescope_wash"
    assert len(rep.citations) >= 1
    assert all(c in rep.top_doc_ids for c in rep.citations)
    assert len(rep.causal_paths) >= 1
    assert "vision_score=0.910" in rep.grounded_summary


def test_graphrag_ablation_evaluates_all_modes():
    corpus = build_industrial_kg(seed=0, n_incidents_per_fault=8)
    pipe = GraphRAGPipeline(corpus.store, corpus.documents, seed=0)
    res, reports = evaluate_graphrag_modes(pipe, corpus.queries[:18], modes=("dense_rag", "kg_only", "graphrag"))
    assert set(res.keys()) == {"dense_rag", "kg_only", "graphrag"}
    assert res["graphrag"]["faithfulness"] == 1.0
    assert res["graphrag"]["path_coverage"] >= res["dense_rag"]["path_coverage"]
    assert len(reports) >= 1


def test_diagnose_cli_helper_returns_structured_grounded_output():
    from scripts.diagnose import format_report_text, run_diagnosis

    res = run_diagnosis(
        query="Tooth flank over-extrusion bulge on 3D-ADAM rack gear",
        mode="graphrag",
        backend="networkx",
        vision_score=0.88,
    )
    assert res["predicted_fault_mode"] == "fault_extrusion_drift"
    assert res["recommended_procedure"] == "proc_extruder_recal"
    txt = format_report_text(res)
    assert "ORION GRAPH RAG DIAGNOSIS" in txt and "Causal KG Traces:" in txt


def test_agent_toolkit_and_multimodal_urgency_escalation():
    from orion.graphrag.tools import OrionGraphAgentToolkit, compute_multimodal_urgency

    corpus = build_industrial_kg(seed=0, n_incidents_per_fault=8)
    pipe = GraphRAGPipeline(corpus.store, corpus.documents, seed=0)
    kit = OrionGraphAgentToolkit(store=corpus.store, pipeline=pipe)

    specs = kit.tool_specs()
    assert {s["name"] for s in specs} == {"kg_lookup", "graphrag_diagnose"}
    lookup = kit.kg_lookup("T30 HPC Outlet Temperature")
    assert lookup["num_subgraph_nodes"] > 0 and len(lookup["triples"]) > 0

    diag = kit.graphrag_diagnose(
        "T30 HPC Outlet Temperature rise on turbofan",
        vision_score=0.92,
        rul_cycles=18.0,
        gnn_confidence=0.55,
    )
    assert diag["predicted_fault_mode"] == "fault_hpc_degradation"
    assert diag["multimodal_urgency"]["urgency_tier"] == "immediate_stop"
    assert diag["multimodal_urgency"]["escalate_human_review"] is True

    nom = compute_multimodal_urgency(vision_score=0.05, rul_cycles=95.0, gnn_confidence=0.98)
    assert nom["urgency_tier"] == "normal" and nom["escalate_human_review"] is False
