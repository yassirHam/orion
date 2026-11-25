"""Paired bootstrap for "does fusion beat the best single modality?" (RQ1).

Test images are resampled with replacement; the *same* resample is scored by
both systems, so the confidence interval is for the paired difference
(fusion - baseline) and accounts for which images happen to be hard.
"""
from __future__ import annotations

from typing import Callable

import numpy as np


def paired_bootstrap(metric: Callable[[np.ndarray], float | None], n_items: int,
                     n_boot: int = 1000, seed: int = 0) -> dict:
    """``metric(idx)`` returns the difference on the resampled item indices."""
    rng = np.random.RandomState(seed)
    point = metric(np.arange(n_items))
    diffs = []
    for _ in range(n_boot):
        idx = rng.randint(0, n_items, n_items)
        d = metric(idx)
        if d is not None and np.isfinite(d):
            diffs.append(d)
    diffs = np.array(diffs)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "diff": float(point),
        "ci95": [float(lo), float(hi)],
        "p_le_0": float((diffs <= 0).mean()),   # one-sided bootstrap p-value for H1: diff > 0
        "n_boot": int(diffs.size),
    }
