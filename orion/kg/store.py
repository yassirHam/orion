"""Dual-backend Knowledge Graph store: in-memory NetworkX and live Neo4j Cypher.

Both backends implement the exact same ``GraphStore`` interface so unit tests,
CPU-only CI runs, and offline experiments work identically via NetworkX while
production/demo runs can persist and query directly in Neo4j via Bolt.
"""
from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Any, Iterable, Protocol, runtime_checkable

import networkx as nx

from .schema import EntityNode, NODE_TYPES, RelationEdge, Subgraph


@runtime_checkable
class GraphStore(Protocol):
    def add_node(self, node: EntityNode) -> None: ...
    def add_edge(self, edge: RelationEdge) -> None: ...
    def add_nodes(self, nodes: Iterable[EntityNode]) -> None: ...
    def add_edges(self, edges: Iterable[RelationEdge]) -> None: ...
    def get_node(self, node_id: str) -> EntityNode | None: ...
    def all_nodes(self, node_type: str | None = None) -> list[EntityNode]: ...
    def all_edges(self, relation: str | None = None) -> list[RelationEdge]: ...
    def neighbors(self, node_id: str, direction: str = "both") -> list[tuple[RelationEdge, EntityNode]]: ...
    def k_hop_subgraph(self, seed_ids: Iterable[str], hops: int = 2, max_nodes: int = 60) -> Subgraph: ...
    def find_paths(self, source_id: str, target_id: str, max_hops: int = 4) -> list[list[str]]: ...
    def stats(self) -> dict[str, Any]: ...
    def clear(self) -> None: ...
    def close(self) -> None: ...


class InMemoryGraphStore:
    """Fast, deterministic NetworkX-backed Knowledge Graph store."""

    def __init__(self) -> None:
        self._g: nx.MultiDiGraph = nx.MultiDiGraph()
        self._nodes: dict[str, EntityNode] = {}

    @property
    def nx_graph(self) -> nx.MultiDiGraph:
        return self._g

    def add_node(self, node: EntityNode) -> None:
        self._nodes[node.node_id] = node
        self._g.add_node(
            node.node_id,
            node_type=node.node_type,
            name=node.name,
            description=node.description,
            **node.properties,
        )

    def add_edge(self, edge: RelationEdge) -> None:
        if edge.source not in self._nodes or edge.target not in self._nodes:
            raise KeyError(
                f"Both endpoints must exist before adding edge ({edge.source} -> {edge.target})."
            )
        # Deduplicate same (source, target, relation)
        for existing in self._g.get_edge_data(edge.source, edge.target, default={}).values():
            if existing.get("relation") == edge.relation:
                return
        self._g.add_edge(
            edge.source,
            edge.target,
            relation=edge.relation,
            weight=float(edge.weight),
            properties=dict(edge.properties),
        )

    def add_nodes(self, nodes: Iterable[EntityNode]) -> None:
        for n in nodes:
            self.add_node(n)

    def add_edges(self, edges: Iterable[RelationEdge]) -> None:
        for e in edges:
            self.add_edge(e)

    def get_node(self, node_id: str) -> EntityNode | None:
        return self._nodes.get(node_id)

    def all_nodes(self, node_type: str | None = None) -> list[EntityNode]:
        if node_type is None:
            return list(self._nodes.values())
        return [n for n in self._nodes.values() if n.node_type == node_type]

    def all_edges(self, relation: str | None = None) -> list[RelationEdge]:
        out: list[RelationEdge] = []
        for u, v, data in self._g.edges(data=True):
            if relation is not None and data["relation"] != relation:
                continue
            out.append(
                RelationEdge(
                    source=u,
                    target=v,
                    relation=data["relation"],
                    weight=float(data.get("weight", 1.0)),
                    properties=dict(data.get("properties", {})),
                )
            )
        return out

    def neighbors(self, node_id: str, direction: str = "both") -> list[tuple[RelationEdge, EntityNode]]:
        if node_id not in self._nodes:
            return []
        out: list[tuple[RelationEdge, EntityNode]] = []
        if direction in ("out", "both"):
            for _, v, data in self._g.out_edges(node_id, data=True):
                out.append((
                    RelationEdge(node_id, v, data["relation"], float(data.get("weight", 1.0)), dict(data.get("properties", {}))),
                    self._nodes[v],
                ))
        if direction in ("in", "both"):
            for u, _, data in self._g.in_edges(node_id, data=True):
                out.append((
                    RelationEdge(u, node_id, data["relation"], float(data.get("weight", 1.0)), dict(data.get("properties", {}))),
                    self._nodes[u],
                ))
        return out

    def k_hop_subgraph(self, seed_ids: Iterable[str], hops: int = 2, max_nodes: int = 60) -> Subgraph:
        valid_seeds = [s for s in seed_ids if s in self._nodes]
        visited: set[str] = set(valid_seeds)
        q: deque[tuple[str, int]] = deque((s, 0) for s in valid_seeds)

        while q and len(visited) < max_nodes:
            cur, depth = q.popleft()
            if depth >= hops:
                continue
            nbrs = list(self._g.successors(cur)) + list(self._g.predecessors(cur))
            for nxt in sorted(set(nbrs)):
                if nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, depth + 1))
                    if len(visited) >= max_nodes:
                        break

        sub_nodes = {nid: self._nodes[nid] for nid in visited}
        sub_edges: list[RelationEdge] = []
        for u, v, data in self._g.edges(data=True):
            if u in visited and v in visited:
                sub_edges.append(
                    RelationEdge(
                        source=u,
                        target=v,
                        relation=data["relation"],
                        weight=float(data.get("weight", 1.0)),
                        properties=dict(data.get("properties", {})),
                    )
                )
        return Subgraph(seed_ids=valid_seeds, nodes=sub_nodes, edges=sub_edges)

    def find_paths(self, source_id: str, target_id: str, max_hops: int = 4) -> list[list[str]]:
        if source_id not in self._nodes or target_id not in self._nodes:
            return []
        from itertools import islice

        undirected = self._g.to_undirected()
        try:
            shortest = list(islice(nx.all_shortest_paths(undirected, source=source_id, target=target_id), 10))
        except nx.NetworkXNoPath:
            return []
        return [p for p in shortest if len(p) - 1 <= max_hops]

    def personalized_pagerank(self, seed_weights: dict[str, float], alpha: float = 0.85) -> dict[str, float]:
        if not self._nodes:
            return {}
        undirected = nx.Graph()
        undirected.add_nodes_from(self._nodes.keys())
        for u, v, data in self._g.edges(data=True):
            w = float(data.get("weight", 1.0))
            if undirected.has_edge(u, v):
                undirected[u][v]["weight"] += w
            else:
                undirected.add_edge(u, v, weight=w)
        pers = {nid: float(seed_weights.get(nid, 0.0)) for nid in self._nodes}
        total = sum(pers.values())
        if total <= 0:
            return {nid: 0.0 for nid in self._nodes}
        pers = {k: v / total for k, v in pers.items()}
        return nx.pagerank(undirected, alpha=alpha, personalization=pers, weight="weight")

    def stats(self) -> dict[str, Any]:
        by_type = {t: 0 for t in NODE_TYPES}
        for n in self._nodes.values():
            by_type[n.node_type] = by_type.get(n.node_type, 0) + 1
        by_rel: dict[str, int] = {}
        for _, _, d in self._g.edges(data=True):
            r = d["relation"]
            by_rel[r] = by_rel.get(r, 0) + 1
        return {
            "backend": "networkx",
            "num_nodes": len(self._nodes),
            "num_edges": self._g.number_of_edges(),
            "nodes_by_type": by_type,
            "edges_by_relation": by_rel,
        }

    def save_json(self, path: Path) -> None:
        payload = {
            "nodes": [
                {
                    "node_id": n.node_id,
                    "node_type": n.node_type,
                    "name": n.name,
                    "description": n.description,
                    "properties": n.properties,
                }
                for n in self._nodes.values()
            ],
            "edges": [
                {
                    "source": e.source,
                    "target": e.target,
                    "relation": e.relation,
                    "weight": e.weight,
                    "properties": e.properties,
                }
                for e in self.all_edges()
            ],
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: Path) -> "InMemoryGraphStore":
        data = json.loads(path.read_text(encoding="utf-8"))
        store = cls()
        for n in data["nodes"]:
            store.add_node(EntityNode(**n))
        for e in data["edges"]:
            store.add_edge(RelationEdge(**e))
        return store

    def clear(self) -> None:
        self._g.clear()
        self._nodes.clear()

    def close(self) -> None:
        pass


class Neo4jGraphStore:
    """Production Neo4j Bolt/Cypher backend implementing the same GraphStore API."""

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "orion_dev_pass",
        database: str = "neo4j",
    ) -> None:
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "neo4j driver is required for Neo4jGraphStore. Install with `pip install neo4j`."
            ) from exc

        self._uri = uri
        self._database = database
        self._driver = GraphDatabase.driver(uri, auth=(user, password))
        self._driver.verify_connectivity()
        self._ensure_constraints()

    def _ensure_constraints(self) -> None:
        with self._driver.session(database=self._database) as session:
            session.run(
                "CREATE CONSTRAINT orion_entity_id IF NOT EXISTS "
                "FOR (n:OrionEntity) REQUIRE n.node_id IS UNIQUE"
            )

    def add_node(self, node: EntityNode) -> None:
        props_json = json.dumps(node.properties, sort_keys=True)
        cypher = (
            f"MERGE (n:OrionEntity:`{node.node_type}` {{node_id: $node_id}}) "
            "SET n.node_type = $node_type, n.name = $name, "
            "    n.description = $description, n.properties_json = $props_json"
        )
        with self._driver.session(database=self._database) as session:
            session.run(
                cypher,
                node_id=node.node_id,
                node_type=node.node_type,
                name=node.name,
                description=node.description,
                props_json=props_json,
            )

    def add_edge(self, edge: RelationEdge) -> None:
        props_json = json.dumps(edge.properties, sort_keys=True)
        cypher = (
            "MATCH (u:OrionEntity {node_id: $source}), (v:OrionEntity {node_id: $target}) "
            f"MERGE (u)-[r:`{edge.relation}`]->(v) "
            "SET r.relation = $relation, r.weight = $weight, r.properties_json = $props_json"
        )
        with self._driver.session(database=self._database) as session:
            session.run(
                cypher,
                source=edge.source,
                target=edge.target,
                relation=edge.relation,
                weight=float(edge.weight),
                props_json=props_json,
            )

    def add_nodes(self, nodes: Iterable[EntityNode]) -> None:
        by_type: dict[str, list[dict[str, Any]]] = {}
        for n in nodes:
            by_type.setdefault(n.node_type, []).append({
                "node_id": n.node_id,
                "node_type": n.node_type,
                "name": n.name,
                "description": n.description,
                "props_json": json.dumps(n.properties, sort_keys=True),
            })
        with self._driver.session(database=self._database) as session:
            for ntype, rows in by_type.items():
                cypher = (
                    "UNWIND $rows AS row "
                    f"MERGE (n:OrionEntity:`{ntype}` {{node_id: row.node_id}}) "
                    "SET n.node_type = row.node_type, n.name = row.name, "
                    "    n.description = row.description, n.properties_json = row.props_json"
                )
                session.run(cypher, rows=rows)

    def add_edges(self, edges: Iterable[RelationEdge]) -> None:
        by_rel: dict[str, list[dict[str, Any]]] = {}
        for e in edges:
            by_rel.setdefault(e.relation, []).append({
                "source": e.source,
                "target": e.target,
                "relation": e.relation,
                "weight": float(e.weight),
                "props_json": json.dumps(e.properties, sort_keys=True),
            })
        with self._driver.session(database=self._database) as session:
            for rel, rows in by_rel.items():
                cypher = (
                    "UNWIND $rows AS row "
                    "MATCH (u:OrionEntity {node_id: row.source}), (v:OrionEntity {node_id: row.target}) "
                    f"MERGE (u)-[r:`{rel}`]->(v) "
                    "SET r.relation = row.relation, r.weight = row.weight, r.properties_json = row.props_json"
                )
                session.run(cypher, rows=rows)

    @staticmethod
    def _record_to_node(rec: Any) -> EntityNode:
        props = json.loads(rec.get("properties_json") or "{}")
        return EntityNode(
            node_id=rec["node_id"],
            node_type=rec["node_type"],
            name=rec["name"],
            description=rec.get("description") or "",
            properties=props,
        )

    def get_node(self, node_id: str) -> EntityNode | None:
        with self._driver.session(database=self._database) as session:
            row = session.run(
                "MATCH (n:OrionEntity {node_id: $node_id}) RETURN n",
                node_id=node_id,
            ).single()
            return self._record_to_node(row["n"]) if row else None

    def all_nodes(self, node_type: str | None = None) -> list[EntityNode]:
        q = (
            f"MATCH (n:OrionEntity:`{node_type}`) RETURN n"
            if node_type
            else "MATCH (n:OrionEntity) RETURN n"
        )
        with self._driver.session(database=self._database) as session:
            return [self._record_to_node(r["n"]) for r in session.run(q)]

    def all_edges(self, relation: str | None = None) -> list[RelationEdge]:
        rel_clause = f"[r:`{relation}`]" if relation else "[r]"
        q = f"MATCH (u:OrionEntity)-{rel_clause}->(v:OrionEntity) RETURN u.node_id AS s, v.node_id AS t, type(r) AS rel, r.weight AS w, r.properties_json AS pj"
        with self._driver.session(database=self._database) as session:
            out = []
            for r in session.run(q):
                out.append(
                    RelationEdge(
                        source=r["s"],
                        target=r["t"],
                        relation=r["rel"],
                        weight=float(r["w"] if r["w"] is not None else 1.0),
                        properties=json.loads(r["pj"] or "{}"),
                    )
                )
            return out

    def neighbors(self, node_id: str, direction: str = "both") -> list[tuple[RelationEdge, EntityNode]]:
        if direction == "out":
            pattern = "(u:OrionEntity {node_id: $nid})-[r]->(v:OrionEntity)"
        elif direction == "in":
            pattern = "(v:OrionEntity)-[r]->(u:OrionEntity {node_id: $nid})"
        else:
            pattern = "(u:OrionEntity {node_id: $nid})-[r]-(v:OrionEntity)"
        q = f"MATCH {pattern} RETURN startNode(r).node_id AS s, endNode(r).node_id AS t, type(r) AS rel, r.weight AS w, r.properties_json AS pj, v"
        with self._driver.session(database=self._database) as session:
            out = []
            for r in session.run(q, nid=node_id):
                edge = RelationEdge(
                    source=r["s"],
                    target=r["t"],
                    relation=r["rel"],
                    weight=float(r["w"] if r["w"] is not None else 1.0),
                    properties=json.loads(r["pj"] or "{}"),
                )
                out.append((edge, self._record_to_node(r["v"])))
            return out

    def k_hop_subgraph(self, seed_ids: Iterable[str], hops: int = 2, max_nodes: int = 60) -> Subgraph:
        seeds = list(seed_ids)
        if not seeds:
            return Subgraph(seed_ids=[], nodes={}, edges=[])
        q_nodes = (
            f"MATCH (s:OrionEntity) WHERE s.node_id IN $seeds "
            f"MATCH p=(s)-[*0..{int(hops)}]-(m:OrionEntity) "
            f"WITH DISTINCT m LIMIT $limit RETURN m"
        )
        with self._driver.session(database=self._database) as session:
            nodes = {
                n.node_id: n
                for n in (self._record_to_node(r["m"]) for r in session.run(q_nodes, seeds=seeds, limit=max_nodes))
            }
            nids = list(nodes.keys())
            q_edges = (
                "MATCH (u:OrionEntity)-[r]->(v:OrionEntity) "
                "WHERE u.node_id IN $nids AND v.node_id IN $nids "
                "RETURN u.node_id AS s, v.node_id AS t, type(r) AS rel, r.weight AS w, r.properties_json AS pj"
            )
            edges = [
                RelationEdge(
                    source=r["s"],
                    target=r["t"],
                    relation=r["rel"],
                    weight=float(r["w"] if r["w"] is not None else 1.0),
                    properties=json.loads(r["pj"] or "{}"),
                )
                for r in session.run(q_edges, nids=nids)
            ]
        return Subgraph(seed_ids=[s for s in seeds if s in nodes], nodes=nodes, edges=edges)

    def find_paths(self, source_id: str, target_id: str, max_hops: int = 4) -> list[list[str]]:
        if source_id == target_id:
            return [[source_id]]
        q = (
            f"MATCH p=allShortestPaths((a:OrionEntity {{node_id: $src}})-[*1..{int(max_hops)}]-(b:OrionEntity {{node_id: $dst}})) "
            "RETURN [n IN nodes(p) | n.node_id] AS path LIMIT 10"
        )
        with self._driver.session(database=self._database) as session:
            return [r["path"] for r in session.run(q, src=source_id, dst=target_id)]

    def stats(self) -> dict[str, Any]:
        with self._driver.session(database=self._database) as session:
            n_nodes = session.run("MATCH (n:OrionEntity) RETURN count(n) AS c").single()["c"]
            n_edges = session.run("MATCH (:OrionEntity)-[r]->(:OrionEntity) RETURN count(r) AS c").single()["c"]
            by_type = {
                r["t"]: r["c"]
                for r in session.run("MATCH (n:OrionEntity) RETURN n.node_type AS t, count(n) AS c")
            }
            by_rel = {
                r["rel"]: r["c"]
                for r in session.run("MATCH (:OrionEntity)-[r]->(:OrionEntity) RETURN type(r) AS rel, count(r) AS c")
            }
        return {
            "backend": "neo4j",
            "uri": self._uri,
            "num_nodes": int(n_nodes),
            "num_edges": int(n_edges),
            "nodes_by_type": by_type,
            "edges_by_relation": by_rel,
        }

    def clear(self) -> None:
        with self._driver.session(database=self._database) as session:
            session.run("MATCH (n:OrionEntity) DETACH DELETE n")

    def close(self) -> None:
        self._driver.close()


def create_store(backend: str = "networkx", **kwargs: Any) -> GraphStore:
    """Factory returning an InMemoryGraphStore or Neo4jGraphStore."""
    if backend == "networkx":
        return InMemoryGraphStore()
    if backend == "neo4j":
        return Neo4jGraphStore(**kwargs)
    raise ValueError(f"Unsupported backend '{backend}'. Choose 'networkx' or 'neo4j'.")
