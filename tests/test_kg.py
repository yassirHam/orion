"""Tests for ORION Month 1 — Industrial Knowledge Graph (NetworkX + Neo4j interface)."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.kg.builder import build_industrial_kg  # noqa: E402
from orion.kg.schema import EntityNode, RelationEdge  # noqa: E402
from orion.kg.store import InMemoryGraphStore  # noqa: E402


def test_schema_validates_node_and_relation_types():
    with pytest.raises(ValueError):
        EntityNode("x", "InvalidType", "Bad")
    with pytest.raises(ValueError):
        RelationEdge("a", "b", "INVALID_REL")


def test_inmemory_store_crud_subgraph_and_json_roundtrip(tmp_path):
    store = InMemoryGraphStore()
    store.add_nodes([
        EntityNode("a1", "Asset", "Engine A"),
        EntityNode("c1", "Component", "HPC Blade"),
        EntityNode("f1", "FaultMode", "HPC Degradation"),
        EntityNode("p1", "Procedure", "SOP-101"),
    ])
    store.add_edges([
        RelationEdge("a1", "c1", "HAS_COMPONENT"),
        RelationEdge("c1", "f1", "CAUSED_BY"),
        RelationEdge("f1", "p1", "MITIGATED_BY"),
    ])

    sub = store.k_hop_subgraph(["a1"], hops=2)
    assert {"a1", "c1", "f1"}.issubset(sub.nodes.keys())
    paths = store.find_paths("a1", "p1", max_hops=4)
    assert paths and paths[0] == ["a1", "c1", "f1", "p1"]

    snap = tmp_path / "kg.json"
    store.save_json(snap)
    loaded = InMemoryGraphStore.load_json(snap)
    assert loaded.stats()["num_nodes"] == 4
    assert loaded.stats()["num_edges"] == 3


def test_industrial_kg_builder_is_deterministic_and_connected():
    c1 = build_industrial_kg(seed=0, n_incidents_per_fault=10)
    c2 = build_industrial_kg(seed=0, n_incidents_per_fault=10)
    assert c1.store.stats() == c2.store.stats()
    assert len(c1.fault_modes) == 6
    assert len(c1.documents) > 20
    assert len(c1.queries) > 30
    # Verify multi-hop path exists from Asset to Procedure
    paths = c1.store.find_paths("asset_turbofan_hpc", "proc_borescope_wash", max_hops=5)
    assert len(paths) >= 1


def test_neo4j_live_backend_if_running():
    """Live Neo4j integration test — runs automatically when Docker Neo4j is up, skips otherwise."""
    import socket

    try:
        with socket.create_connection(("127.0.0.1", 7687), timeout=1.0):
            pass
    except OSError:
        pytest.skip("Local Neo4j Bolt port 7687 is not running")

    from orion.kg.store import Neo4jGraphStore

    try:
        store = Neo4jGraphStore(uri="bolt://localhost:7687", user="neo4j", password="orion_dev_pass")
    except Exception as exc:
        pytest.skip(f"Neo4j unreachable or not yet ready: {exc}")

    try:
        nx_corpus = build_industrial_kg(seed=0, n_incidents_per_fault=5, backend="networkx")
        nx_stats = nx_corpus.store.stats()
        corpus = build_industrial_kg(seed=0, n_incidents_per_fault=5, backend="neo4j")
        stats = corpus.store.stats()
        assert stats["backend"] == "neo4j"
        assert stats["num_nodes"] == nx_stats["num_nodes"]
        assert stats["num_edges"] == nx_stats["num_edges"]
        assert stats["edges_by_relation"] == nx_stats["edges_by_relation"]
        sub = corpus.store.k_hop_subgraph(["asset_turbofan_hpc"], hops=2, max_nodes=30)
        assert "asset_turbofan_hpc" in sub.nodes and len(sub.edges) > 0
        paths = corpus.store.find_paths("asset_turbofan_hpc", "proc_borescope_wash", max_hops=5)
        assert len(paths) >= 1
        corpus.store.close()
    finally:
        store.close()


def test_real_cmapss_kg_builder_has_zero_sop_leakage_if_downloaded():
    """Verify real NASA C-MAPSS KG + PyG builder has zero SOP target-edge leakage."""
    cmapss_root = Path(__file__).resolve().parents[1] / "data" / "cmapss"
    if not (cmapss_root / "train_FD001.txt").exists():
        pytest.skip("NASA C-MAPSS data not downloaded")

    from orion.kg.cmapss_kg import build_real_cmapss_kg_and_pyg

    bundle = build_real_cmapss_kg_and_pyg(root=cmapss_root, subset="FD001", seed=0, backend="networkx")
    d = bundle.pyg_bundle.data
    assert int(d.test_mask.sum()) == 100  # 100 official NASA FD001 test engines
    assert not (d.train_mask & d.val_mask).any()
    assert not (d.train_mask & d.test_mask).any()
    # Zero Incident -> Procedure edges in message passing
    proc_set = {bundle.pyg_bundle.node_to_idx[n.node_id] for n in bundle.store.all_nodes("Procedure")}
    inc_set = {bundle.pyg_bundle.node_to_idx[n.node_id] for n in bundle.store.all_nodes("Incident")}
    ei = d.edge_index
    for i in range(ei.size(1)):
        u, v = int(ei[0, i]), int(ei[1, i])
        assert not ((u in inc_set and v in proc_set) or (v in inc_set and u in proc_set))
