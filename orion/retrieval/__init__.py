"""ORION Months 1 & 3 — Hybrid retrieval, IR metrics, and calibrated retrieval fusion."""
from .metrics import (
    average_precision,
    evaluate_rankings,
    mrr,
    ndcg_at_k,
    paired_bootstrap_ir,
    recall_at_k,
)
from .retrievers import (
    BM25Retriever,
    DenseRetriever,
    GNNRetriever,
    GraphRetriever,
    link_entities,
)
from .fusion import (
    CalibratedScoreFusion,
    naive_average_fusion,
    reciprocal_rank_fusion,
    rank_from_scores,
)

__all__ = [
    "recall_at_k",
    "mrr",
    "ndcg_at_k",
    "average_precision",
    "evaluate_rankings",
    "paired_bootstrap_ir",
    "BM25Retriever",
    "DenseRetriever",
    "GraphRetriever",
    "GNNRetriever",
    "link_entities",
    "CalibratedScoreFusion",
    "naive_average_fusion",
    "reciprocal_rank_fusion",
    "rank_from_scores",
]
