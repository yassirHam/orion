"""ORION Month 3 — Retrieval Fusion strategies (RRF, calibrated z-score, simplex-tuned).

Mirrors the calibration discipline of ``orion/fusion/strategies.py``:
per-retriever score statistics and fusion weights are fitted strictly on a
held-out validation query split — never on test queries.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import Mapping, Sequence

import numpy as np

from .metrics import ndcg_at_k


def rank_from_scores(scores: Mapping[str, float]) -> list[str]:
    """Deterministic descending sort (tie-broken by doc_id)."""
    return [doc_id for doc_id, _ in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]


def reciprocal_rank_fusion(
    retriever_scores: Mapping[str, Mapping[str, float]],
    k: int = 60,
    weights: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """Reciprocal Rank Fusion (Cormack et al., SIGIR 2009)."""
    fused: dict[str, float] = {}
    for name, scores in retriever_scores.items():
        w = float(weights.get(name, 1.0)) if weights else 1.0
        ranked = rank_from_scores(scores)
        for rank_idx, doc_id in enumerate(ranked, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + w / (k + rank_idx)
    return fused


def naive_average_fusion(
    retriever_scores: Mapping[str, Mapping[str, float]],
) -> dict[str, float]:
    """Uncalibrated raw score mean (ablation baseline — vulnerable to scale mismatch)."""
    names = list(retriever_scores.keys())
    all_ids = sorted({doc_id for s in retriever_scores.values() for doc_id in s})
    return {
        doc_id: float(np.mean([retriever_scores[n].get(doc_id, 0.0) for n in names]))
        for doc_id in all_ids
    }


@dataclass
class RetrieverCalib:
    """Mean and std of a retriever's scores estimated on validation queries only."""

    mean: float
    std: float

    def z(self, score: float) -> float:
        return (score - self.mean) / self.std


class CalibratedScoreFusion:
    """Validation-calibrated z-score fusion with equal, max, or simplex-tuned weights."""

    def __init__(self, mode: str = "z_weighted") -> None:
        if mode not in {"z_mean", "z_max", "z_weighted"}:
            raise ValueError(f"Unknown mode '{mode}'. Choose 'z_mean', 'z_max', or 'z_weighted'.")
        self.mode = mode
        self.calibs: dict[str, RetrieverCalib] = {}
        self.weights: dict[str, float] = {}

    def fit(
        self,
        val_retriever_scores: Sequence[Mapping[str, Mapping[str, float]]],
        val_relevant_sets: Sequence[set[str]] | None = None,
        grid_step: float = 0.2,
    ) -> "CalibratedScoreFusion":
        if not val_retriever_scores:
            raise ValueError("Need at least one validation query to calibrate fusion.")
        names = sorted(val_retriever_scores[0].keys())

        # 1. Fit z-score mean/std per retriever on validation query scores only
        for name in names:
            vals = [s for q in val_retriever_scores for s in q[name].values()]
            mu = float(np.mean(vals))
            sd = max(float(np.std(vals)), 1e-6)
            self.calibs[name] = RetrieverCalib(mu, sd)

        # 2. Equal weights by default
        self.weights = {n: 1.0 / len(names) for n in names}

        # 3. For z_weighted, select convex weights on validation nDCG@5 via simplex grid
        if self.mode == "z_weighted" and val_relevant_sets is not None:
            steps = np.round(np.arange(0.0, 1.0 + 1e-9, grid_step), 4)
            best_score = -1.0
            best_w = self.weights
            for combo in product(steps, repeat=len(names)):
                if abs(sum(combo) - 1.0) > 1e-4:
                    continue
                cand_w = dict(zip(names, combo))
                ndcgs = []
                for q_scores, rel in zip(val_retriever_scores, val_relevant_sets):
                    fused = self._combine(q_scores, cand_w)
                    ndcgs.append(ndcg_at_k(rank_from_scores(fused), rel, k=5))
                mean_ndcg = float(np.mean(ndcgs))
                if mean_ndcg > best_score + 1e-9:
                    best_score = mean_ndcg
                    best_w = cand_w
            self.weights = best_w
        return self

    def _combine(
        self,
        retriever_scores: Mapping[str, Mapping[str, float]],
        weights: Mapping[str, float],
    ) -> dict[str, float]:
        names = list(self.calibs.keys())
        all_ids = sorted({doc_id for n in names for doc_id in retriever_scores[n]})
        out: dict[str, float] = {}
        for doc_id in all_ids:
            zs = [self.calibs[n].z(retriever_scores[n].get(doc_id, 0.0)) for n in names]
            if self.mode == "z_max":
                out[doc_id] = float(max(zs))
            elif self.mode == "z_mean":
                out[doc_id] = float(np.mean(zs))
            else:
                out[doc_id] = float(sum(weights[n] * z for n, z in zip(names, zs)))
        return out

    def fuse(self, retriever_scores: Mapping[str, Mapping[str, float]]) -> dict[str, float]:
        if not self.calibs:
            raise RuntimeError("CalibratedScoreFusion must be fitted before calling fuse().")
        return self._combine(retriever_scores, self.weights)
