"""Tests for the Month-1 vision pipeline: metrics, coreset, PatchCore, loader."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.vision.metrics import (  # noqa: E402
    aupro, boxes_from_map, calibrate_threshold, image_auroc, operating_point, pixel_auroc,
    region_detection,
)
from orion.vision.mvtec import load_image_and_mask, load_mvtec, split_normal_validation  # noqa: E402
from orion.vision.patchcore import PatchCore, PatchCoreConfig, anomaly_maps, greedy_coreset  # noqa: E402


# ----------------------------------------------------------------- metrics
def _aupro_bruteforce(masks, maps, fpr_limit=0.3, n_thr=4000):
    """Reference implementation: explicit threshold sweep (MVTec protocol)."""
    from scipy import ndimage

    regions = []
    for i in range(masks.shape[0]):
        lab, n = ndimage.label(masks[i], structure=np.ones((3, 3)))
        regions += [(i, lab == k) for k in range(1, n + 1)]
    neg = ~masks.astype(bool)
    thr = np.unique(maps)[::-1]
    if thr.size > n_thr:
        thr = thr[np.linspace(0, thr.size - 1, n_thr).astype(int)]
    fprs, pros = [0.0], [0.0]
    for t in thr:
        pred = maps >= t
        fprs.append((pred & neg).sum() / neg.sum())
        pros.append(np.mean([(pred[i] & r).sum() / r.sum() for i, r in regions]))
    fprs, pros = np.array(fprs), np.array(pros)
    keep = fprs <= fpr_limit
    f, p = fprs[keep], pros[keep]
    nxt = np.argmax(fprs > fpr_limit) if (fprs > fpr_limit).any() else None
    if nxt:
        p_lim = np.interp(fpr_limit, [fprs[nxt - 1], fprs[nxt]], [pros[nxt - 1], pros[nxt]])
        f, p = np.r_[f, fpr_limit], np.r_[p, p_lim]
    return np.trapezoid(p, f) / fpr_limit


def test_aupro_matches_bruteforce():
    rng = np.random.RandomState(0)
    masks = np.zeros((6, 32, 32), dtype=bool)
    masks[0, 4:10, 4:10] = True       # big region
    masks[0, 20:22, 25:27] = True     # tiny region in the same image
    masks[3, 10:20, 10:14] = True
    maps = rng.rand(6, 32, 32) + 0.8 * masks
    exact = aupro(masks, maps)
    ref = _aupro_bruteforce(masks, maps)
    assert exact == pytest.approx(ref, abs=2e-3)


def test_aupro_perfect_and_random():
    masks = np.zeros((4, 16, 16), dtype=bool)
    masks[1, 2:6, 2:6] = True
    masks[2, 8:9, 8:12] = True
    perfect = masks.astype(float) + 0.01 * np.random.RandomState(1).rand(*masks.shape)
    assert aupro(masks, perfect) == pytest.approx(1.0, abs=1e-6)
    rand = np.random.RandomState(2).rand(*masks.shape)
    # random scores: PRO(fpr) ~= fpr  => normalised area ~= 0.15
    assert 0.05 < aupro(masks, rand) < 0.3


def test_aupro_weights_regions_equally():
    """A missed small region must cost as much as a missed big region."""
    masks = np.zeros((2, 40, 40), dtype=bool)
    masks[0, 0:20, 0:20] = True   # 400 px
    masks[1, 0:2, 0:2] = True     # 4 px
    maps = np.zeros((2, 40, 40))
    maps[0][masks[0]] = 1.0       # find only the big one
    # curve: (fpr 0, pro .5) then straight to (1, 1) -> pro(.3) = .65,
    # area = .3 * (.5 + .65) / 2 = .1725 -> normalised .575
    assert aupro(masks, maps) == pytest.approx(0.575, abs=1e-6)
    assert pixel_auroc(masks, maps) > 0.95  # pixel AUROC barely notices the miss


def test_image_metrics_and_operating_point():
    y = np.array([0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.8, 0.25])
    assert image_auroc(y, s) == pytest.approx(5 / 6)
    assert image_auroc(np.zeros(3), np.arange(3)) is None
    op = operating_point(y, s, threshold=0.25)
    assert op["confusion_matrix"] == [[2, 1], [0, 2]]
    assert op["recall"] == 1.0 and op["fpr"] == pytest.approx(1 / 3)
    assert calibrate_threshold(np.arange(101), 0.99) == pytest.approx(99.0)


def test_boxes_and_region_detection():
    amap = np.zeros((32, 32))
    amap[2:8, 3:9] = 1.0
    amap[20, 20] = 1.0  # single pixel: filtered by min_area
    boxes = boxes_from_map(amap, 0.5, min_area=4)
    assert len(boxes) == 1 and boxes[0]["box"] == [3, 2, 9, 8]
    masks = np.zeros((2, 32, 32), dtype=bool)
    masks[0, 4:6, 4:6] = True
    masks[0, 25:28, 25:28] = True
    maps = np.stack([amap, np.zeros((32, 32))])
    res = region_detection(masks, maps, np.array([1, 0]), threshold=0.5, min_area=4)
    assert res["region_recall"] == 0.5 and res["false_regions_per_good_image"] == 0.0


# ------------------------------------------------------------------ coreset
def test_greedy_coreset_is_deterministic_and_covers_clusters():
    rng = torch.Generator().manual_seed(0)
    centers = torch.tensor([[0.0, 0.0], [10.0, 0.0], [0.0, 10.0], [10.0, 10.0]])
    x = torch.cat([c + 0.1 * torch.randn(50, 2, generator=rng) for c in centers])
    a = greedy_coreset(x, 4, projection_dim=0, seed=3)
    b = greedy_coreset(x, 4, projection_dim=0, seed=3)
    assert torch.equal(a, b)
    # k-center with k = #clusters picks exactly one point per cluster
    assert sorted((a // 50).tolist()) == [0, 1, 2, 3]


def test_patchcore_flags_injected_anomaly():
    g = torch.Generator().manual_seed(0)
    normal = torch.randn(20, 8, 6, 6, generator=g) * 0.1
    test = torch.randn(4, 8, 6, 6, generator=g) * 0.1
    test[2, :, 3, 3] += 5.0  # one anomalous patch in image 2
    for mode in ("reweighted", "max", "topk"):
        pc = PatchCore(PatchCoreConfig(coreset_ratio=0.5, projection_dim=4, image_score=mode), seed=0)
        img, patch = pc.fit(normal).predict(test)
        assert int(img.argmax()) == 2, mode
        assert patch.shape == (4, 6, 6)
        assert patch[2].argmax().item() == 3 * 6 + 3
    maps = anomaly_maps(patch, out_size=24, sigma=1.0)
    assert maps.shape == (4, 24, 24)
    assert int(maps.reshape(4, -1).max(1).values.argmax()) == 2


# ------------------------------------------------------------------- loader
def _fake_category(root: Path) -> None:
    def save(p: Path, arr):
        p.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(arr).save(p)

    rng = np.random.RandomState(0)
    for i in range(10):
        save(root / "cat/train/good" / f"{i:03d}.png", (rng.rand(40, 40, 3) * 255).astype(np.uint8))
    save(root / "cat/test/good/000.png", np.zeros((40, 40, 3), np.uint8))
    save(root / "cat/test/crack/000.png", np.zeros((40, 40, 3), np.uint8))
    mask = np.zeros((40, 40), np.uint8)
    mask[10:20, 10:20] = 255
    save(root / "cat/ground_truth/crack/000_mask.png", mask)


def test_loader_masks_and_validation_split(tmp_path):
    _fake_category(tmp_path)
    train, test = load_mvtec(str(tmp_path), "cat")
    assert len(train) == 10 and len(test) == 2
    crack = next(s for s in test if s.label == 1)
    assert crack.mask_path.endswith("000_mask.png")
    fit, val = split_normal_validation(train, 0.2)
    assert len(val) == 2 and not {s.path for s in fit} & {s.path for s in val}
    assert split_normal_validation(train, 0.2) == (fit, val)  # deterministic
    x, m = load_image_and_mask(crack, resize=40, crop=40, mask_size=20)
    assert x.shape == (3, 40, 40) and m.shape == (20, 20)
    assert m.sum().item() == 25  # 10x10 square at half resolution
