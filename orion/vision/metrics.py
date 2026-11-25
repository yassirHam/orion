"""Anomaly-detection metrics (O2.4).

* ``image_auroc``  — detection: ranks defective above good images.
* ``pixel_auroc``  — localisation, pixel-wise; dominated by large defects.
* ``aupro``        — localisation, *region*-wise (Bergmann et al., IJCV 2021):
  area under the per-region-overlap curve up to a false-positive rate of 30 %,
  normalised to [0,1]. Every connected defect region counts equally, so small
  defects are not drowned out by large ones — the standard MVTec metric.
* ``f1_max``       — best achievable F1 over thresholds (threshold-free
  summary of the precision/recall trade-off, used by VisA benchmarks).
* ``operating_point`` — precision/recall/F1/FPR at a threshold calibrated on
  *normal validation images only* (what a deployment actually gets).
* ``region_detection`` — defect "detection" view: fraction of ground-truth
  defect regions hit by a predicted region and false regions per good image.

AUPRO is computed exactly with one global sort instead of sampling ~200
thresholds: PRO(t) = (1/K) sum_k |{p in R_k : s_p >= t}| / |R_k| is a cumulative
sum of per-pixel weights 1/(K |R_k|) over pixels sorted by score.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage
from sklearn.metrics import precision_recall_curve, roc_auc_score

_EIGHT = np.ones((3, 3), dtype=int)


def image_auroc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    labels = np.asarray(labels).astype(int)
    if len(np.unique(labels)) < 2:
        return None
    return float(roc_auc_score(labels, np.asarray(scores, dtype=np.float64)))


def pixel_auroc(masks: np.ndarray, maps: np.ndarray) -> float | None:
    y = np.asarray(masks).reshape(-1).astype(np.uint8)
    if y.min() == y.max():
        return None
    return float(roc_auc_score(y, np.asarray(maps, dtype=np.float32).reshape(-1)))


def aupro(masks: np.ndarray, maps: np.ndarray, fpr_limit: float = 0.3) -> float | None:
    masks = np.asarray(masks).astype(bool)
    maps = np.asarray(maps, dtype=np.float64)
    if masks.shape != maps.shape:
        raise ValueError(f"shape mismatch {masks.shape} vs {maps.shape}")
    weights = np.zeros(masks.shape, dtype=np.float64)
    n_regions = 0
    labels_all = []
    for i in range(masks.shape[0]):
        lab, n = ndimage.label(masks[i], structure=_EIGHT)
        labels_all.append((lab, n))
        n_regions += n
    if n_regions == 0:
        return None
    for i, (lab, n) in enumerate(labels_all):
        if n == 0:
            continue
        counts = np.bincount(lab.ravel())
        w = np.zeros_like(counts, dtype=np.float64)
        w[1:] = 1.0 / (n_regions * counts[1:])
        weights[i] = w[lab]
    neg = ~masks
    n_neg = int(neg.sum())
    if n_neg == 0:
        return None
    s = maps.ravel()
    order = np.argsort(-s, kind="stable")
    s_sorted = s[order]
    pro = np.cumsum(weights.ravel()[order])
    fpr = np.cumsum(neg.ravel()[order]) / n_neg
    # keep the last index of every run of tied scores (one point per threshold)
    keep = np.r_[np.nonzero(np.diff(s_sorted))[0], s_sorted.size - 1]
    fpr = np.r_[0.0, fpr[keep]]
    pro = np.r_[0.0, pro[keep]]
    cut = np.searchsorted(fpr, fpr_limit, side="right")
    if cut < fpr.size:
        # linear interpolation of PRO at exactly fpr_limit
        f0, f1 = fpr[cut - 1], fpr[cut]
        p0, p1 = pro[cut - 1], pro[cut]
        p_lim = p0 + (p1 - p0) * (fpr_limit - f0) / max(f1 - f0, 1e-12)
        fpr = np.r_[fpr[:cut], fpr_limit]
        pro = np.r_[pro[:cut], p_lim]
    return float(np.trapezoid(pro, fpr) / fpr_limit)


def f1_max(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float] | None:
    """Return (best F1, threshold achieving it)."""
    labels = np.asarray(labels).astype(int)
    if len(np.unique(labels)) < 2:
        return None
    p, r, t = precision_recall_curve(labels, scores)
    f1 = 2 * p * r / np.clip(p + r, 1e-12, None)
    best = int(np.nanargmax(f1[:-1])) if t.size else 0
    return float(f1[best]), float(t[best]) if t.size else float("nan")


def calibrate_threshold(normal_scores: np.ndarray, quantile: float = 0.99) -> float:
    """Threshold from *normal-only* data: accept ~(1-quantile) false alarms."""
    return float(np.quantile(np.asarray(normal_scores, dtype=np.float64), quantile))


def operating_point(labels: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    labels = np.asarray(labels).astype(int)
    pred = (np.asarray(scores) >= threshold).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return {
        "threshold": float(threshold),
        "precision": prec,
        "recall": rec,
        "f1": 2 * prec * rec / (prec + rec) if prec + rec else 0.0,
        "fpr": fp / (fp + tn) if fp + tn else 0.0,
        "confusion_matrix": [[tn, fp], [fn, tp]],  # rows true [good, defective]
    }


def boxes_from_map(amap: np.ndarray, threshold: float, min_area: int = 16) -> list[dict]:
    """Connected components of ``amap >= threshold`` as scored boxes (x0,y0,x1,y1)."""
    lab, n = ndimage.label(amap >= threshold, structure=_EIGHT)
    boxes = []
    for k, sl in enumerate(ndimage.find_objects(lab), start=1):
        if sl is None:
            continue
        region = lab[sl] == k
        area = int(region.sum())
        if area < min_area:
            continue
        ys, xs = sl
        boxes.append({
            "box": [int(xs.start), int(ys.start), int(xs.stop), int(ys.stop)],
            "area": area,
            "score": float(amap[sl][region].max()),
        })
    return sorted(boxes, key=lambda b: -b["score"])


def region_detection(masks: np.ndarray, maps: np.ndarray, labels: np.ndarray,
                     threshold: float, min_area: int = 16) -> dict:
    """Region-level detection at a pixel threshold.

    * ``region_recall`` — share of GT defect regions overlapped by >=1 predicted
      region (a defect is "found" if the operator is pointed at it);
    * ``false_regions_per_good_image`` — predicted regions on defect-free images.
    """
    hit, total, false_regions = 0, 0, 0
    n_good = int((np.asarray(labels) == 0).sum())
    for m, a, y in zip(masks, maps, labels, strict=True):
        pred_lab, _ = ndimage.label(a >= threshold, structure=_EIGHT)
        counts = np.bincount(pred_lab.ravel())
        small = np.nonzero(counts < min_area)[0]
        pred = (pred_lab > 0) & ~np.isin(pred_lab, small)
        if y == 0:
            false_regions += len(boxes_from_map(a, threshold, min_area))
            continue
        gt_lab, n = ndimage.label(m.astype(bool), structure=_EIGHT)
        total += n
        for k in range(1, n + 1):
            if (pred & (gt_lab == k)).any():
                hit += 1
    return {
        "pixel_threshold": float(threshold),
        "region_recall": hit / total if total else None,
        "gt_regions": total,
        "false_regions_per_good_image": false_regions / n_good if n_good else None,
    }
