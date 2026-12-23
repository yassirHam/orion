"""Standard information retrieval metrics and paired bootstrap significance testing."""
from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence

import numpy as np


def recall_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int = 5) -> float:
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked_ids[:k] if doc_id in relevant)
    return hits / len(relevant)


def hit_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int = 5) -> float:
    return 1.0 if any(doc_id in relevant for doc_id in ranked_ids[:k]) else 0.0


def mrr(ranked_ids: Sequence[str], relevant: set[str]) -> float:
    for idx, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            return 1.0 / idx
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[str], relevant: set[str], k: int = 5) -> float:
    if not relevant:
        return 0.0
    dcg = 0.0
    for idx, doc_id in enumerate(ranked_ids[:k], start=1):
        if doc_id in relevant:
            dcg += 1.0 / math.log2(idx + 1)
    ideal_hits = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(idx + 1) for idx in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def average_precision(ranked_ids: Sequence[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hits = 0
    prec_sum = 0.0
    for idx, doc_id in enumerate(ranked_ids, start=1):
        if doc_id in relevant:
            hits += 1
            prec_sum += hits / idx
    return prec_sum / len(relevant)


def evaluate_rankings(
    rankings: Sequence[Sequence[str]],
    relevant_sets: Sequence[set[str]],
    ks: Iterable[int] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Compute mean IR metrics across a list of queries."""
    n = len(rankings)
    if n == 0:
        return {}
    metrics: dict[str, float] = {
        "mrr": float(np.mean([mrr(r, rel) for r, rel in zip(rankings, relevant_sets)])),
        "map": float(np.mean([average_precision(r, rel) for r, rel in zip(rankings, relevant_sets)])),
    }
    for k in ks:
        metrics[f"recall@{k}"] = float(
            np.mean([recall_at_k(r, rel, k=k) for r, rel in zip(rankings, relevant_sets)])
        )
        metrics[f"ndcg@{k}"] = float(
            np.mean([ndcg_at_k(r, rel, k=k) for r, rel in zip(rankings, relevant_sets)])
        )
        metrics[f"hit@{k}"] = float(
            np.mean([hit_at_k(r, rel, k=k) for r, rel in zip(rankings, relevant_sets)])
        )
    return metrics


def paired_bootstrap_ir(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_boot: int = 1000,
    seed: int = 0,
) -> dict[str, object]:
    """Paired bootstrap over per-query metrics (a - b), matching orion.fusion.stats."""
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1 or len(a) == 0:
        raise ValueError("scores_a and scores_b must be non-empty 1-D arrays of equal length.")
    diff_vec = a - b
    obs = float(diff_vec.mean())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff_vec), size=(n_boot, len(diff_vec)))
    boot = diff_vec[idx].mean(axis=1)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "diff": obs,
        "ci95": [float(lo), float(hi)],
        "p_le_0": float(np.mean(boot <= 0.0)),
    }


def per_query_metric(
    rankings: Sequence[Sequence[str]],
    relevant_sets: Sequence[set[str]],
    fn: Callable[[Sequence[str], set[str]], float],
) -> list[float]:
    return [float(fn(r, rel)) for r, rel in zip(rankings, relevant_sets)]
