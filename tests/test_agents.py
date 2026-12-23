"""Unit and boundary tests for ORION planning agents, KG query tool, decision fusion, and PPO digital twin."""
from __future__ import annotations

import pytest

from orion.agents import (
    IndustrialPlanningAgent,
    build_default_registry,
    fuse_multimodal_decision,
    query_maintenance_plan,
)
from orion.kg.builder import build_industrial_kg
from orion.rl import PPOPolicy, TurbineDigitalTwinEnv, TwinConfig, evaluate_policy, train_ppo


def test_decision_fusion_safety_floor_and_ordering():
    low = fuse_multimodal_decision(vision_score=0.1, rul_cycles=120.0, graph_confidence=0.1)
    med = fuse_multimodal_decision(vision_score=0.55, rul_cycles=60.0, graph_confidence=0.5)
    crit = fuse_multimodal_decision(vision_score=0.95, rul_cycles=10.0, graph_confidence=0.85)
    assert low.urgency_level == "LOW" and low.recommended_action == "continue"
    assert low.priority_score < med.priority_score < crit.priority_score
    assert crit.urgency_level == "CRITICAL" and crit.recommended_action == "immediate_stop"

    # Severe single-modality signal cannot be diluted below CRITICAL
    single_crit = fuse_multimodal_decision(vision_score=0.05, rul_cycles=10.0, graph_confidence=0.1)
    assert single_crit.priority_score >= 0.82
    assert single_crit.urgency_level == "CRITICAL"


def test_kg_maintenance_query_and_tool_schemas():
    corpus = build_industrial_kg(seed=0, n_incidents_per_fault=5, backend="networkx")
    res = query_maintenance_plan(corpus.store, "T30", max_hops=3)
    assert len(res["matched_nodes"]) >= 1
    assert len(res["procedures"]) >= 1
    assert len(res["paths"]) >= 1

    reg = build_default_registry(corpus.store)
    schemas = reg.list_schemas()
    assert len(schemas) == 3
    assert {s["function"]["name"] for s in schemas} == {
        "kg_maintenance_lookup",
        "rul_horizon_forecast",
        "multimodal_decision_fusion",
    }


def test_planning_agent_trace_and_uncertainty_escalation():
    corpus = build_industrial_kg(seed=0, n_incidents_per_fault=5, backend="networkx")
    agent = IndustrialPlanningAgent(corpus.store)

    nominal = agent.plan(query="T30 nominal check", vision_score=0.1, rul_cycles=115.0, uncertainty_entropy=0.2)
    assert nominal.urgency_level == "LOW"
    assert nominal.escalated_to_human is False
    assert len(nominal.trace) >= 3

    uncertain = agent.plan(query="T30 vibration spike", vision_score=0.4, rul_cycles=75.0, uncertainty_entropy=1.5)
    assert uncertain.escalated_to_human is True

    critical = agent.plan(query="T30 HPC Outlet Temperature", vision_score=0.92, rul_cycles=14.0)
    assert critical.urgency_level == "CRITICAL"
    assert critical.escalated_to_human is True
    assert len(critical.procedures) >= 1


def test_ppo_runs_and_evaluates_on_digital_twin():
    cfg = TwinConfig(max_steps=60)
    env = TurbineDigitalTwinEnv(cfg=cfg, seed=0)
    net = train_ppo(env, episodes=16, seed=0)
    stats = evaluate_policy(PPOPolicy(net), cfg=cfg, n_episodes=5, seed=10)
    assert "mean_reward" in stats and "mean_failures" in stats


def test_fusion_missing_telemetry_and_partial_modalities():
    # All modalities missing must NOT default to nominal continue
    empty = fuse_multimodal_decision()
    assert empty.urgency_level == "UNKNOWN"
    assert empty.recommended_action == "inspect"
    assert empty.priority_score == 0.5
    assert empty.weights_used == {}

    # Missing vision score: uses RUL condition modality only (graph confidence is reliability metadata)
    no_vis = fuse_multimodal_decision(rul_cycles=40.0, graph_confidence=0.85)
    assert set(no_vis.weights_used) == {"rul"}
    assert "graph" not in no_vis.component_risks

    # Missing RUL prediction: uses vision condition modality only
    no_rul = fuse_multimodal_decision(vision_score=0.72, graph_confidence=0.85)
    assert set(no_rul.weights_used) == {"vision"}
    assert "graph" not in no_rul.component_risks

    # Missing condition telemetry with high KG retrieval confidence must NOT escalate to CRITICAL
    kg_only = fuse_multimodal_decision(graph_confidence=0.95)
    assert kg_only.urgency_level == "UNKNOWN"
    assert kg_only.recommended_action == "inspect"
    assert kg_only.priority_score == 0.5


def test_fusion_exact_safety_boundaries_and_conflicts():
    # Exact RUL == 15 cycles triggers CRITICAL safety floor
    at_15 = fuse_multimodal_decision(vision_score=0.05, rul_cycles=15.0, graph_confidence=0.1)
    assert at_15.urgency_level == "CRITICAL" and at_15.priority_score >= 0.82

    # Slightly above RUL == 15 (16 cycles) with low vision uses normal fusion
    above_15 = fuse_multimodal_decision(vision_score=0.05, rul_cycles=16.0, graph_confidence=0.1)
    assert above_15.urgency_level != "CRITICAL"

    # Exact vision == 0.90 triggers CRITICAL safety floor even when RUL is healthy
    vis_90 = fuse_multimodal_decision(vision_score=0.90, rul_cycles=120.0, graph_confidence=0.1)
    assert vis_90.urgency_level == "CRITICAL" and vis_90.priority_score >= 0.82

    # Vision == 0.89 with healthy RUL follows normal fusion
    vis_89 = fuse_multimodal_decision(vision_score=0.89, rul_cycles=120.0, graph_confidence=0.1)
    assert vis_89.urgency_level != "CRITICAL"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"vision_score": float("nan")},
        {"vision_score": float("inf")},
        {"vision_score": 1.25},
        {"vision_score": -0.1},
        {"rul_cycles": -5.0},
        {"uncertainty_entropy": -0.5},
        {"graph_confidence": 1.5},
        {"vision_score": True},
    ],
)
def test_fusion_rejects_invalid_numeric_inputs(kwargs):
    with pytest.raises(ValueError):
        fuse_multimodal_decision(**kwargs)


def test_planner_missing_telemetry_and_missing_sop_escalation():
    corpus = build_industrial_kg(seed=0, n_incidents_per_fault=5, backend="networkx")
    agent = IndustrialPlanningAgent(corpus.store)

    # All telemetry missing + unknown query -> UNKNOWN, inspect, human escalation
    missing = agent.plan(query="unrecognized_asset_xyz")
    assert missing.urgency_level == "UNKNOWN"
    assert missing.recommended_action == "inspect"
    assert missing.escalated_to_human is True

    # Missing telemetry WITH a successful KG match & SOPs -> still UNKNOWN/inspect (never CRITICAL)
    kg_match_no_tel = agent.plan(query="T30 HPC Outlet Temperature")
    assert len(kg_match_no_tel.procedures) >= 1
    assert kg_match_no_tel.urgency_level == "UNKNOWN"
    assert kg_match_no_tel.recommended_action == "inspect"
    assert kg_match_no_tel.escalated_to_human is True

    # Elevated risk with no matching SOP in KG -> human escalation
    no_sop = agent.plan(query="unrecognized_asset_xyz", vision_score=0.72, rul_cycles=45.0)
    assert len(no_sop.procedures) == 0
    assert no_sop.escalated_to_human is True
