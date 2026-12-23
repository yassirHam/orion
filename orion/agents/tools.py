"""Structured tool registry and Knowledge Graph maintenance query for ORION agents."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from orion.agents.decision_fusion import fuse_multimodal_decision
from orion.kg.store import GraphStore


@dataclass
class AgentTool:
    name: str
    description: str
    parameters_schema: dict[str, Any]
    fn: Callable[..., dict[str, Any]]

    def invoke(self, **kwargs: Any) -> dict[str, Any]:
        return self.fn(**kwargs)

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters_schema,
            },
        }


class ToolRegistry:
    """Registry of typed, bounded tools callable by the planning agent."""

    def __init__(self) -> None:
        self._tools: dict[str, AgentTool] = {}

    def register(self, tool: AgentTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> AgentTool:
        if name not in self._tools:
            raise KeyError(f"Unknown agent tool: {name}")
        return self._tools[name]

    def list_schemas(self) -> list[dict[str, Any]]:
        return [t.openai_schema() for t in self._tools.values()]

    @property
    def names(self) -> list[str]:
        return sorted(self._tools.keys())


def query_maintenance_plan(store: GraphStore, keyword: str, max_hops: int = 3) -> dict[str, Any]:
    """Cross-axis KG query: resolve a sensor/defect keyword to linked fault modes and SOPs."""
    needle = keyword.strip().lower()
    if not needle:
        return {"matched_nodes": [], "fault_modes": [], "procedures": [], "paths": []}

    matched = [
        n for n in store.all_nodes()
        if needle in n.node_id.lower() or needle in n.name.lower() or needle in str(n.properties).lower()
    ]
    fault_ids: list[str] = []
    proc_ids: list[str] = []
    paths: list[list[str]] = []

    for node in matched[:6]:
        sub = store.k_hop_subgraph([node.node_id], hops=max_hops)
        for sn in sub.nodes.values():
            if sn.node_type == "FaultMode" and sn.node_id not in fault_ids:
                fault_ids.append(sn.node_id)
            elif sn.node_type == "Procedure" and sn.node_id not in proc_ids:
                proc_ids.append(sn.node_id)

    for src in matched[:3]:
        for dst in proc_ids[:3]:
            found = store.find_paths(src.node_id, dst, max_hops=max_hops)
            for p in found[:2]:
                if p not in paths:
                    paths.append(p)

    return {
        "query": keyword,
        "matched_nodes": [n.node_id for n in matched[:6]],
        "fault_modes": fault_ids,
        "procedures": proc_ids,
        "paths": paths[:6],
    }


def forecast_rul_horizon(current_rul: float, wear_rate: float = 1.05, horizon_cycles: int = 20) -> dict[str, Any]:
    """Short-horizon remaining useful life projection with conservative uncertainty band."""
    rul = max(0.0, float(current_rul))
    rate = max(0.5, min(3.0, float(wear_rate)))
    h = max(1, min(100, int(horizon_cycles)))
    projected = max(0.0, rul - h * rate)
    # Uncertainty widens with forecast horizon (calibrated to C-MAPSS late-life RMSE ~5.7-9.7)
    sigma = round(2.5 + 0.18 * h, 2)
    return {
        "current_rul": round(rul, 2),
        "horizon_cycles": h,
        "projected_rul": round(projected, 2),
        "ci95_low": round(max(0.0, projected - 1.96 * sigma), 2),
        "ci95_high": round(projected + 1.96 * sigma, 2),
        "maintenance_window_breached": projected <= 50.0,
    }


def build_default_registry(store: GraphStore) -> ToolRegistry:
    """Create the default industrial agent toolkit backed by a GraphStore."""
    reg = ToolRegistry()
    reg.register(
        AgentTool(
            name="kg_maintenance_lookup",
            description="Query the industrial Knowledge Graph for fault modes, SOPs, and causal paths.",
            parameters_schema={
                "type": "object",
                "properties": {"keyword": {"type": "string"}, "max_hops": {"type": "integer"}},
                "required": ["keyword"],
            },
            fn=lambda keyword, max_hops=3: query_maintenance_plan(store, keyword, max_hops=max_hops),
        )
    )
    reg.register(
        AgentTool(
            name="rul_horizon_forecast",
            description="Project engine Remaining Useful Life over a forward operating horizon with 95% bounds.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "current_rul": {"type": "number"},
                    "wear_rate": {"type": "number"},
                    "horizon_cycles": {"type": "integer"},
                },
                "required": ["current_rul"],
            },
            fn=forecast_rul_horizon,
        )
    )
    reg.register(
        AgentTool(
            name="multimodal_decision_fusion",
            description="Fuse vision anomaly score, RUL estimate, and graph confidence into maintenance urgency.",
            parameters_schema={
                "type": "object",
                "properties": {
                    "vision_score": {"type": "number"},
                    "rul_cycles": {"type": "number"},
                    "graph_confidence": {"type": "number"},
                    "uncertainty_entropy": {"type": "number"},
                },
            },
            fn=lambda **kw: fuse_multimodal_decision(**kw).to_dict(),
        )
    )
    return reg
