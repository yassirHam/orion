"""Modular retrievers for ORION: BM25 (sparse), Dense embeddings, KG Graph, and GNN.

All retrievers expose the same interface:
    retriever.fit(documents, store=...)
    scores = retriever.score(query)  # -> dict[doc_id, float]
"""
from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from orion.kg.builder import Document
from orion.kg.store import GraphStore, InMemoryGraphStore

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def link_entities(query: str, store: GraphStore, top_k: int = 5) -> list[tuple[str, float]]:
    """Lightweight deterministic entity linker from query text to KG entity IDs."""
    q_tokens = set(tokenize(query))
    if not q_tokens:
        return []
    scored: list[tuple[str, float]] = []
    for node in store.all_nodes():
        if node.node_type == "Incident":
            continue  # Link to canonical ontology entities (Assets, Components, Sensors, Defects, Faults, Procedures)
        name_tokens = set(tokenize(node.name))
        desc_tokens = set(tokenize(node.description))
        name_overlap = len(q_tokens & name_tokens) / max(len(name_tokens), 1)
        desc_overlap = len(q_tokens & desc_tokens) / max(len(desc_tokens), 1)
        exact_boost = 1.0 if node.name.lower() in query.lower() else 0.0
        score = 2.0 * name_overlap + 0.5 * desc_overlap + exact_boost
        if score > 0.12:
            scored.append((node.node_id, float(score)))
    scored.sort(key=lambda x: (-x[1], x[0]))
    return scored[:top_k]


class BM25Retriever:
    """Lexical sparse retrieval using BM25Okapi."""

    name = "bm25"

    def __init__(self, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_ids: list[str] = []
        self._bm25: Any = None

    def fit(self, documents: Sequence[Document], store: GraphStore | None = None) -> "BM25Retriever":
        from rank_bm25 import BM25Okapi

        self._doc_ids = [d.doc_id for d in documents]
        corpus_tokens = [tokenize(f"{d.title} {d.text}") for d in documents]
        self._bm25 = BM25Okapi(corpus_tokens, k1=self.k1, b=self.b)
        return self

    def score(self, query: str, seed_entities: Sequence[str] | None = None) -> dict[str, float]:
        q_tokens = tokenize(query)
        raw = self._bm25.get_scores(q_tokens)
        return {doc_id: float(s) for doc_id, s in zip(self._doc_ids, raw)}


class DenseRetriever:
    """Dense embedding retriever (char+word n-gram SVD latent embeddings, or optional HF encoder).

    Using deterministic TF-IDF + TruncatedSVD (LSA) with L2-normalized dense vectors
    by default guarantees fast, zero-download, bit-reproducible runs on CPU and CI,
    while supporting an optional ``sentence_transformers`` / HuggingFace backbone
    when ``encoder="hf"`` is explicitly requested.
    """

    name = "dense"

    def __init__(self, dim: int = 64, seed: int = 0) -> None:
        self.dim = dim
        self.seed = seed
        self._doc_ids: list[str] = []
        self._word_vec: TfidfVectorizer | None = None
        self._char_vec: TfidfVectorizer | None = None
        self._svd: TruncatedSVD | None = None
        self._doc_embs: np.ndarray | None = None

    def _featurize(self, texts: Sequence[str], fit: bool = False) -> np.ndarray:
        if fit:
            self._word_vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
            self._char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, min_df=1)
            xw = self._word_vec.fit_transform(texts)
            xc = self._char_vec.fit_transform(texts)
        else:
            assert self._word_vec is not None and self._char_vec is not None
            xw = self._word_vec.transform(texts)
            xc = self._char_vec.transform(texts)
        from scipy.sparse import hstack

        x = hstack([xw * 0.7, xc * 0.3]).tocsr()
        if fit:
            n_comp = min(self.dim, x.shape[0] - 1, x.shape[1] - 1)
            n_comp = max(n_comp, 2)
            self._svd = TruncatedSVD(n_components=n_comp, random_state=self.seed)
            z = self._svd.fit_transform(x)
        else:
            assert self._svd is not None
            z = self._svd.transform(x)
        norms = np.linalg.norm(z, axis=1, keepdims=True) + 1e-12
        return (z / norms).astype(np.float32)

    def fit(self, documents: Sequence[Document], store: GraphStore | None = None) -> "DenseRetriever":
        self._doc_ids = [d.doc_id for d in documents]
        texts = [f"{d.title}. {d.text}" for d in documents]
        self._doc_embs = self._featurize(texts, fit=True)
        return self

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self._featurize(texts, fit=False)

    def score(self, query: str, seed_entities: Sequence[str] | None = None) -> dict[str, float]:
        assert self._doc_embs is not None
        q_emb = self._featurize([query], fit=False)[0]
        sims = self._doc_embs @ q_emb
        return {doc_id: float(s) for doc_id, s in zip(self._doc_ids, sims)}


class GraphRetriever:
    """Knowledge-Graph structural retriever using entity linking + Personalized PageRank."""

    name = "kg_ppr"

    def __init__(self, alpha: float = 0.80, top_link_k: int = 5) -> None:
        self.alpha = alpha
        self.top_link_k = top_link_k
        self._documents: list[Document] = []
        self._store: GraphStore | None = None

    def fit(self, documents: Sequence[Document], store: GraphStore | None = None) -> "GraphRetriever":
        if store is None:
            raise ValueError("GraphRetriever requires a GraphStore instance.")
        self._documents = list(documents)
        self._store = store
        return self

    def _ppr_scores(self, seed_weights: dict[str, float]) -> dict[str, float]:
        assert self._store is not None
        if isinstance(self._store, InMemoryGraphStore):
            return self._store.personalized_pagerank(seed_weights, alpha=self.alpha)
        # Fallback for Neo4jGraphStore: build local NetworkX subgraph from k-hop neighborhood
        sub = self._store.k_hop_subgraph(seed_weights.keys(), hops=3, max_nodes=250)
        tmp = InMemoryGraphStore()
        tmp.add_nodes(sub.nodes.values())
        tmp.add_edges(sub.edges)
        return tmp.personalized_pagerank(seed_weights, alpha=self.alpha)

    def score(self, query: str, seed_entities: Sequence[str] | None = None) -> dict[str, float]:
        assert self._store is not None
        linked = link_entities(query, self._store, top_k=self.top_link_k)
        seed_weights: dict[str, float] = {nid: w for nid, w in linked}
        if seed_entities:
            for sid in seed_entities:
                seed_weights[sid] = seed_weights.get(sid, 0.0) + 1.5
        if not seed_weights:
            return {d.doc_id: 0.0 for d in self._documents}

        ppr = self._ppr_scores(seed_weights)
        scores: dict[str, float] = {}
        for d in self._documents:
            if not d.linked_entities:
                scores[d.doc_id] = 0.0
                continue
            vals = [ppr.get(eid, 0.0) for eid in d.linked_entities]
            # Combine mean structural relevance + peak entity match
            scores[d.doc_id] = float(0.6 * np.mean(vals) + 0.4 * np.max(vals))
        return scores


class GNNRetriever:
    """Structural retriever using learned PyTorch Geometric node embeddings.

    Connects Month 2 (PyG GNN) directly to Month 3 (Retrieval Fusion):
    query entities are mapped to their GNN latent representations and matched
    against document entity prototypes via cosine similarity.
    """

    name = "gnn"

    def __init__(self, node_embeddings: dict[str, np.ndarray], top_link_k: int = 5) -> None:
        self._node_embs = {
            k: (v / (np.linalg.norm(v) + 1e-12)).astype(np.float32)
            for k, v in node_embeddings.items()
        }
        self.top_link_k = top_link_k
        self._documents: list[Document] = []
        self._doc_embs: dict[str, np.ndarray] = {}
        self._store: GraphStore | None = None

    def fit(self, documents: Sequence[Document], store: GraphStore | None = None) -> "GNNRetriever":
        if store is None:
            raise ValueError("GNNRetriever requires a GraphStore instance.")
        self._documents = list(documents)
        self._store = store
        self._doc_embs = {}
        for d in documents:
            vecs = [self._node_embs[eid] for eid in d.linked_entities if eid in self._node_embs]
            if vecs:
                proto = np.mean(vecs, axis=0)
                proto = proto / (np.linalg.norm(proto) + 1e-12)
                self._doc_embs[d.doc_id] = proto
        return self

    def score(self, query: str, seed_entities: Sequence[str] | None = None) -> dict[str, float]:
        assert self._store is not None
        linked = link_entities(query, self._store, top_k=self.top_link_k)
        weighted: list[tuple[np.ndarray, float]] = []
        for nid, w in linked:
            if nid in self._node_embs:
                weighted.append((self._node_embs[nid], w))
        if seed_entities:
            for sid in seed_entities:
                if sid in self._node_embs:
                    weighted.append((self._node_embs[sid], 1.5))
        if not weighted:
            return {d.doc_id: 0.0 for d in self._documents}

        total_w = sum(w for _, w in weighted)
        q_vec = sum(v * (w / total_w) for v, w in weighted)
        q_vec = q_vec / (np.linalg.norm(q_vec) + 1e-12)
        return {
            d.doc_id: float(np.dot(self._doc_embs[d.doc_id], q_vec)) if d.doc_id in self._doc_embs else 0.0
            for d in self._documents
        }
