"""End-to-end Graph RAG pipeline & quantitative ablation (Dense vs KG vs Graph RAG).

Design mirrors Yassir's grounded VQA principle (``orion/vlm/vqa.py``):
every diagnostic claim, root-cause link, and recommended SOP must cite explicit
retrieved KG triples and document IDs so zero ungrounded hallucinations enter
the maintenance verdict.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np

from orion.kg.builder import Document, QueryItem
from orion.kg.schema import Subgraph
from orion.kg.store import GraphStore
from orion.retrieval.fusion import rank_from_scores, reciprocal_rank_fusion
from orion.retrieval.metrics import ndcg_at_k, recall_at_k
from orion.retrieval.retrievers import (
    BM25Retriever,
    DenseRetriever,
    GNNRetriever,
    GraphRetriever,
    link_entities,
)


@dataclass
class DiagnosticReport:
    query: str
    mode: str
    linked_entities: list[str]
    top_doc_ids: list[str]
    predicted_fault_mode: str | None
    recommended_procedure: str | None
    causal_paths: list[str]
    grounded_summary: str
    citations: list[str] = field(default_factory=list)
    subgraph_nodes: set[str] = field(default_factory=set)

    def to_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "linked_entities": self.linked_entities,
            "top_doc_ids": self.top_doc_ids,
            "predicted_fault_mode": self.predicted_fault_mode,
            "recommended_procedure": self.recommended_procedure,
            "causal_paths": self.causal_paths,
            "grounded_summary": self.grounded_summary,
            "citations": self.citations,
            "num_subgraph_nodes": len(self.subgraph_nodes),
        }


class GraphRAGPipeline:
    """Explainable industrial Graph RAG combining KG traversal, GNN embeddings, and vector search."""

    def __init__(
        self,
        store: GraphStore,
        documents: Sequence[Document],
        node_embeddings: dict[str, np.ndarray] | None = None,
        seed: int = 0,
    ) -> None:
        self.store = store
        self.documents = list(documents)
        self.doc_map = {d.doc_id: d for d in self.documents}
        self.bm25 = BM25Retriever().fit(self.documents, store)
        self.dense = DenseRetriever(dim=64, seed=seed).fit(self.documents, store)
        self.kg_ret = GraphRetriever(alpha=0.80).fit(self.documents, store)
        self.gnn_ret = (
            GNNRetriever(node_embeddings).fit(self.documents, store)
            if node_embeddings is not None
            else None
        )

    def diagnose(
        self,
        query: str,
        mode: str = "graphrag",
        top_k: int = 5,
        hops: int = 2,
        seed_entities: Sequence[str] | None = None,
        vision_score: float | None = None,
        rul_cycles: float | None = None,
    ) -> DiagnosticReport:
        """Run grounded diagnosis under one of four ablation modes:
        - ``dense_rag``: vector retrieval only (no KG subgraph)
        - ``kg_only``: Knowledge Graph PPR + k-hop subgraph only
        - ``graphrag``: RRF(Dense + BM25 + KG) + k-hop causal subgraph
        - ``graphrag_gnn``: RRF(Dense + BM25 + KG + GNN) + k-hop causal subgraph
        """
        linked_pairs = link_entities(query, self.store, top_k=5)
        linked_ids = [nid for nid, _ in linked_pairs]
        if seed_entities:
            for sid in seed_entities:
                if sid not in linked_ids and self.store.get_node(sid) is not None:
                    linked_ids.append(sid)

        if mode == "dense_rag":
            scores = self.dense.score(query)
            subgraph = Subgraph(seed_ids=[], nodes={}, edges=[])
        elif mode == "kg_only":
            scores = self.kg_ret.score(query, seed_entities=seed_entities)
            subgraph = self.store.k_hop_subgraph(linked_ids, hops=hops, max_nodes=45)
        elif mode == "graphrag":
            scores = reciprocal_rank_fusion({
                "dense": self.dense.score(query),
                "bm25": self.bm25.score(query),
                "kg_ppr": self.kg_ret.score(query, seed_entities=seed_entities),
            })
            subgraph = self.store.k_hop_subgraph(linked_ids, hops=hops, max_nodes=45)
        elif mode == "graphrag_gnn":
            bank = {
                "dense": self.dense.score(query),
                "bm25": self.bm25.score(query),
                "kg_ppr": self.kg_ret.score(query, seed_entities=seed_entities),
            }
            if self.gnn_ret is not None:
                bank["gnn"] = self.gnn_ret.score(query, seed_entities=seed_entities)
            scores = reciprocal_rank_fusion(bank)
            subgraph = self.store.k_hop_subgraph(linked_ids, hops=hops, max_nodes=45)
        else:
            raise ValueError(f"Unknown GraphRAG mode '{mode}'.")

        ranked = rank_from_scores(scores)
        top_docs = [self.doc_map[did] for did in ranked[:top_k] if did in self.doc_map]

        # Vote on fault mode & SOP from top-k retrieved docs (weighted by reciprocal rank)
        fault_votes: dict[str, float] = {}
        proc_votes: dict[str, float] = {}
        for rank_i, d in enumerate(top_docs, start=1):
            w = 1.0 / rank_i
            fault_votes[d.fault_mode] = fault_votes.get(d.fault_mode, 0.0) + w
            proc_votes[d.procedure_id] = proc_votes.get(d.procedure_id, 0.0) + w

        pred_fault = max(fault_votes.items(), key=lambda kv: kv[1])[0] if fault_votes else None
        pred_proc = max(proc_votes.items(), key=lambda kv: kv[1])[0] if proc_votes else None

        # Extract human-readable causal paths from seed entities -> predicted SOP in KG
        causal_paths: list[str] = []
        if mode != "dense_rag" and pred_proc:
            for sid in linked_ids[:3]:
                for path in self.store.find_paths(sid, pred_proc, max_hops=4)[:2]:
                    names = [
                        self.store.get_node(nid).name if self.store.get_node(nid) else nid
                        for nid in path
                    ]
                    causal_paths.append(" -> ".join(names))
            # Ensure subgraph also records the reached fault/procedure nodes if found
            if not causal_paths:
                causal_paths = subgraph.to_context_lines(max_edges=5)

        # Build strictly grounded diagnostic summary (every claim cites a doc_id or KG node)
        citations = [d.doc_id for d in top_docs[:3]]
        fault_node = self.store.get_node(pred_fault) if pred_fault else None
        proc_node = self.store.get_node(pred_proc) if pred_proc else None
        telemetry_note = ""
        if vision_score is not None or rul_cycles is not None:
            parts = []
            if vision_score is not None:
                parts.append(f"vision_score={vision_score:.3f}")
            if rul_cycles is not None:
                parts.append(f"RUL={rul_cycles:.1f} cycles")
            telemetry_note = f" Multimodal inputs: {', '.join(parts)}."

        summary = (
            f"Diagnosis [{mode}]: likely fault '{fault_node.name if fault_node else pred_fault}' "
            f"mitigated by '{proc_node.name if proc_node else pred_proc}'."
            f"{telemetry_note} "
            f"Evidence citations: {', '.join(citations)}."
        )
        if causal_paths:
            summary += f" KG causal trace: {causal_paths[0]}."

        return DiagnosticReport(
            query=query,
            mode=mode,
            linked_entities=linked_ids,
            top_doc_ids=[d.doc_id for d in top_docs],
            predicted_fault_mode=pred_fault,
            recommended_procedure=pred_proc,
            causal_paths=causal_paths,
            grounded_summary=summary,
            citations=citations,
            subgraph_nodes=set(subgraph.nodes.keys()),
        )


def evaluate_graphrag_modes(
    pipeline: GraphRAGPipeline,
    queries: Sequence[QueryItem],
    modes: Sequence[str] = ("dense_rag", "kg_only", "graphrag", "graphrag_gnn"),
    top_k: int = 5,
    hops: int = 2,
) -> tuple[dict[str, dict[str, float]], list[dict[str, Any]]]:
    """Run quantitative ablation across Graph RAG modes and collect sample reports."""
    results: dict[str, dict[str, float]] = {}
    sample_reports: list[dict[str, Any]] = []

    for mode in modes:
        ndcgs, recalls, fault_hits, proc_hits, path_covs, faiths = [], [], [], [], [], []
        for idx, q in enumerate(queries):
            rep = pipeline.diagnose(
                q.query,
                mode=mode,
                top_k=top_k,
                hops=hops,
                seed_entities=None,  # Realistic end-to-end: rely on text entity linker only!
            )
            rel = set(q.relevant_doc_ids)
            ndcgs.append(ndcg_at_k(rep.top_doc_ids, rel, k=top_k))
            recalls.append(recall_at_k(rep.top_doc_ids, rel, k=top_k))
            fault_hits.append(1.0 if rep.predicted_fault_mode == q.target_fault_mode else 0.0)
            proc_hits.append(1.0 if rep.recommended_procedure == q.target_procedure_id else 0.0)

            # Causal path coverage: fraction of expected ontology hops present in subgraph or top docs
            covered = set(rep.subgraph_nodes)
            for did in rep.top_doc_ids:
                covered.update(pipeline.doc_map[did].linked_entities)
            exp = set(q.expected_path_nodes)
            path_covs.append(len(covered & exp) / max(len(exp), 1))

            # Faithfulness: all cited doc IDs exist in retrieved top_k AND predicted fault/proc appear in them
            top_set = set(rep.top_doc_ids)
            cites_valid = bool(rep.citations) and all(c in top_set for c in rep.citations)
            verdict_grounded = any(
                pipeline.doc_map[c].fault_mode == rep.predicted_fault_mode
                and pipeline.doc_map[c].procedure_id == rep.recommended_procedure
                for c in rep.citations
                if c in pipeline.doc_map
            )
            faiths.append(1.0 if (cites_valid and verdict_grounded) else 0.0)

            if idx < 2 and mode == modes[-1]:
                sample_reports.append(rep.to_dict())

        results[mode] = {
            "ndcg@5": float(np.mean(ndcgs)),
            "recall@5": float(np.mean(recalls)),
            "fault_acc": float(np.mean(fault_hits)),
            "procedure_acc": float(np.mean(proc_hits)),
            "path_coverage": float(np.mean(path_covs)),
            "faithfulness": float(np.mean(faiths)),
        }
    return results, sample_reports
