"""Cross-axis Agent Tool wrappers & Multimodal Risk Synthesis for ORION.

Bridges Jalal's Knowledge Graph / Graph RAG / GNN axis with:
- Yassir's Vision / VLM / Uncertainty axis (``vision_score``)
- Amal's Agents / LangGraph / RL / Time-Series RUL axis (``rul_cycles``, JSON-schema tools)

Every tool exposes a standard ``TOOL_SPEC`` dict (OpenAI / LangGraph function-calling
schema) plus a deterministic, auditable callable returning grounded JSON.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from orion.graphrag.pipeline import GraphRAGPipeline
from orion.kg.store import GraphStore
from orion.retrieval.retrievers import link_entities


def compute_multimodal_urgency(
    vision_score: float | None = None,
    rul_cycles: float | None = None,
    gnn_confidence: float | None = None,
) -> dict[str, Any]:
    """Combine Vision anomaly score, C-MAPSS RUL estimate, and GNN confidence into an operational urgency tier."""
    risk = 0.0
    signals = 0
    rationale: list[str] = []

    if vision_score is not None:
        v_risk = min(max(float(vision_score), 0.0), 1.0)
        risk += v_risk
        signals += 1
        rationale.append(f"vision_anomaly={v_risk:.2f}")

    if rul_cycles is not None:
        # C-MAPSS decision zone: RUL <= 25 critical, <= 50 elevated, >= 100 nominal
        r_risk = min(max(1.0 - float(rul_cycles) / 100.0, 0.0), 1.0)
        risk += r_risk
        signals += 1
        rationale.append(f"rul_risk={r_risk:.2f} (RUL={rul_cycles:.1f} cycles)")

    mean_risk = (risk / signals) if signals > 0 else 0.5
    if mean_risk >= 0.75:
        tier = "immediate_stop"
    elif mean_risk >= 0.50:
        tier = "schedule_maintenance"
    elif mean_risk >= 0.25:
        tier = "monitor"
    else:
        tier = "normal"

    uncertainty_flag = gnn_confidence is not None and float(gnn_confidence) < 0.70
    if uncertainty_flag:
        rationale.append(f"low_gnn_confidence={gnn_confidence:.2f} -> escalate_human_review")

    return {
        "urgency_tier": tier,
        "risk_score": round(mean_risk, 4),
        "escalate_human_review": uncertainty_flag,
        "rationale": rationale,
    }


@dataclass
class OrionGraphAgentToolkit:
    """LangGraph / tool-use compatible toolkit backed by ORION's KG + Graph RAG."""

    store: GraphStore
    pipeline: GraphRAGPipeline

    def tool_specs(self) -> list[dict[str, Any]]:
        """OpenAI / LangGraph compatible JSON schemas for agent orchestration."""
        return [
            {
                "name": "kg_lookup",
                "description": "Link an industrial symptom, sensor, or asset mention to the ORION Knowledge Graph and return its k-hop causal neighborhood.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "hops": {"type": "integer", "default": 2},
                    },
                    "required": ["query"],
                },
            },
            {
                "name": "graphrag_diagnose",
                "description": "Run grounded Graph RAG diagnosis combining KG paths, retrieval, and optional Vision/RUL telemetry into a cited SOP recommendation.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "vision_score": {"type": "number"},
                        "rul_cycles": {"type": "number"},
                        "gnn_confidence": {"type": "number"},
                    },
                    "required": ["query"],
                },
            },
        ]

    def kg_lookup(self, query: str, hops: int = 2) -> dict[str, Any]:
        linked = link_entities(query, self.store, top_k=5)
        seed_ids = [nid for nid, _ in linked]
        sub = self.store.k_hop_subgraph(seed_ids, hops=hops, max_nodes=35)
        return {
            "linked_entities": [{"node_id": nid, "score": round(w, 3)} for nid, w in linked],
            "num_subgraph_nodes": len(sub.nodes),
            "triples": sub.to_context_lines(max_edges=15),
        }

    def graphrag_diagnose(
        self,
        query: str,
        vision_score: float | None = None,
        rul_cycles: float | None = None,
        gnn_confidence: float | None = None,
    ) -> dict[str, Any]:
        rep = self.pipeline.diagnose(
            query=query,
            mode="graphrag",
            vision_score=vision_score,
            rul_cycles=rul_cycles,
        )
        urgency = compute_multimodal_urgency(
            vision_score=vision_score,
            rul_cycles=rul_cycles,
            gnn_confidence=gnn_confidence,
        )
        out = rep.to_dict()
        out["multimodal_urgency"] = urgency
        return out
