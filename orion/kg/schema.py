"""Typed ontology and data structures for the ORION Industrial Knowledge Graph.

The schema bridges all three ORION axes:
- Vision / 3D-ADAM / MVTec AD: Assets, Components, Defects
- Time-series / C-MAPSS: Sensors, FaultModes, RUL-linked Incidents
- Agents / Maintenance: Procedures (SOPs) and causal paths
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

NODE_TYPES: tuple[str, ...] = (
    "Asset",
    "Component",
    "Defect",
    "Sensor",
    "FaultMode",
    "Procedure",
    "Incident",
)

RELATION_TYPES: tuple[str, ...] = (
    "HAS_COMPONENT",
    "EXHIBITS_DEFECT",
    "MONITORED_BY",
    "INDICATES_FAULT",
    "CAUSED_BY",
    "MITIGATED_BY",
    "RECORDED_ON",
    "AFFECTS_COMPONENT",
    "OBSERVED_SENSOR",
)


@dataclass(frozen=True)
class EntityNode:
    """A typed node in the ORION industrial knowledge graph."""

    node_id: str
    node_type: str
    name: str
    description: str = ""
    properties: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.node_type not in NODE_TYPES:
            raise ValueError(f"Unknown node_type '{self.node_type}'. Expected one of {NODE_TYPES}.")

    def text_representation(self) -> str:
        parts = [f"[{self.node_type}] {self.name}"]
        if self.description:
            parts.append(self.description)
        for k, v in sorted(self.properties.items()):
            if k not in {"fault_label", "split"}:
                parts.append(f"{k}={v}")
        return " | ".join(parts)


@dataclass(frozen=True)
class RelationEdge:
    """A typed directed edge between two entities."""

    source: str
    target: str
    relation: str
    weight: float = 1.0
    properties: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.relation not in RELATION_TYPES:
            raise ValueError(
                f"Unknown relation '{self.relation}'. Expected one of {RELATION_TYPES}."
            )


@dataclass
class Subgraph:
    """Extracted local neighborhood around one or more seed entities."""

    seed_ids: list[str]
    nodes: dict[str, EntityNode]
    edges: list[RelationEdge]

    def triples(self) -> list[tuple[str, str, str]]:
        out = []
        for e in self.edges:
            src_name = self.nodes[e.source].name if e.source in self.nodes else e.source
            dst_name = self.nodes[e.target].name if e.target in self.nodes else e.target
            out.append((src_name, e.relation, dst_name))
        return out

    def to_context_lines(self, max_edges: int = 25) -> list[str]:
        lines = []
        for e in self.edges[:max_edges]:
            src = self.nodes.get(e.source)
            dst = self.nodes.get(e.target)
            s_lbl = f"{src.name} ({src.node_type})" if src else e.source
            d_lbl = f"{dst.name} ({dst.node_type})" if dst else e.target
            lines.append(f"- {s_lbl} --[{e.relation}]--> {d_lbl}")
        return lines
