"""LangGraph-style deterministic state-graph planning agent for industrial maintenance."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import time
from typing import Any

from orion.agents.tools import ToolRegistry, build_default_registry
from orion.kg.store import GraphStore


@dataclass
class PlanStep:
    step_index: int
    node: str
    tool: str
    inputs: dict[str, Any]
    output: dict[str, Any]
    latency_ms: float


@dataclass
class AgentState:
    query: str
    vision_score: float | None = None
    rul_cycles: float | None = None
    wear_rate: float = 1.05
    uncertainty_entropy: float | None = None
    kg_result: dict[str, Any] = field(default_factory=dict)
    rul_forecast: dict[str, Any] = field(default_factory=dict)
    fusion_decision: dict[str, Any] = field(default_factory=dict)
    steps: list[PlanStep] = field(default_factory=list)
    escalated_to_human: bool = False


@dataclass
class AgentPlanReport:
    query: str
    urgency_level: str
    recommended_action: str
    priority_score: float
    escalated_to_human: bool
    procedures: list[str]
    fault_modes: list[str]
    causal_paths: list[list[str]]
    rul_forecast: dict[str, Any]
    fusion_decision: dict[str, Any]
    trace: list[dict[str, Any]]
    total_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class IndustrialPlanningAgent:
    """Multi-step state-graph agent: intake -> kg_lookup -> rul_forecast -> fuse -> guard."""

    def __init__(self, store: GraphStore, registry: ToolRegistry | None = None, entropy_escalation: float = 1.2):
        self.store = store
        self.registry = registry or build_default_registry(store)
        self.entropy_escalation = entropy_escalation

    def _run_tool(self, state: AgentState, node: str, tool_name: str, **kwargs: Any) -> dict[str, Any]:
        t0 = time.perf_counter()
        out = self.registry.get(tool_name).invoke(**kwargs)
        ms = round((time.perf_counter() - t0) * 1000.0, 2)
        state.steps.append(
            PlanStep(
                step_index=len(state.steps) + 1,
                node=node,
                tool=tool_name,
                inputs=kwargs,
                output=out,
                latency_ms=ms,
            )
        )
        return out

    def plan(
        self,
        query: str,
        vision_score: float | None = None,
        rul_cycles: float | None = None,
        wear_rate: float = 1.05,
        uncertainty_entropy: float | None = None,
    ) -> AgentPlanReport:
        t_start = time.perf_counter()
        state = AgentState(
            query=query,
            vision_score=vision_score,
            rul_cycles=rul_cycles,
            wear_rate=wear_rate,
            uncertainty_entropy=uncertainty_entropy,
        )

        # Node 1: Extract primary keyword and query Knowledge Graph
        tokens = [t.strip(",.:;()") for t in query.split() if len(t.strip(",.:;()")) >= 3]
        best_kg: dict[str, Any] = {"matched_nodes": [], "fault_modes": [], "procedures": [], "paths": []}
        for tok in tokens[:5]:
            cand = self._run_tool(state, "kg_lookup", "kg_maintenance_lookup", keyword=tok, max_hops=3)
            if len(cand["procedures"]) > len(best_kg["procedures"]) or (
                len(cand["matched_nodes"]) > len(best_kg["matched_nodes"]) and not best_kg["procedures"]
            ):
                best_kg = cand
                if best_kg["procedures"] and best_kg["paths"]:
                    break
        state.kg_result = best_kg

        # Node 2: Optional forward RUL horizon projection
        if rul_cycles is not None:
            state.rul_forecast = self._run_tool(
                state,
                "rul_forecast",
                "rul_horizon_forecast",
                current_rul=rul_cycles,
                wear_rate=wear_rate,
                horizon_cycles=20,
            )

        # Node 3: Multimodal decision fusion
        if vision_score is None and rul_cycles is None and not best_kg["matched_nodes"]:
            graph_conf: float | None = None
        else:
            graph_conf = 0.85 if best_kg["procedures"] else (0.45 if best_kg["matched_nodes"] else 0.15)
        state.fusion_decision = self._run_tool(
            state,
            "decision_fusion",
            "multimodal_decision_fusion",
            vision_score=vision_score,
            rul_cycles=rul_cycles,
            graph_confidence=graph_conf,
            uncertainty_entropy=uncertainty_entropy,
        )

        # Node 4: Safety & uncertainty escalation guardrail
        high_uncertainty = uncertainty_entropy is not None and uncertainty_entropy >= self.entropy_escalation
        critical_action = state.fusion_decision["urgency_level"] == "CRITICAL"
        insufficient_telemetry = state.fusion_decision["urgency_level"] == "UNKNOWN"
        no_sop_found = len(best_kg["procedures"]) == 0 and (
            state.fusion_decision["priority_score"] >= 0.50 or insufficient_telemetry
        )
        state.escalated_to_human = bool(high_uncertainty or critical_action or insufficient_telemetry or no_sop_found)

        total_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        return AgentPlanReport(
            query=query,
            urgency_level=state.fusion_decision["urgency_level"],
            recommended_action=state.fusion_decision["recommended_action"],
            priority_score=state.fusion_decision["priority_score"],
            escalated_to_human=state.escalated_to_human,
            procedures=best_kg["procedures"],
            fault_modes=best_kg["fault_modes"],
            causal_paths=best_kg["paths"],
            rul_forecast=state.rul_forecast,
            fusion_decision=state.fusion_decision,
            trace=[asdict(s) for s in state.steps],
            total_latency_ms=total_ms,
        )
