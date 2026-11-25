"""Tests for the CLIP scoring logic and VLM helpers without downloading models."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.vlm.clip_anomaly import ClipAnomaly, ClipOutputs, upsample  # noqa: E402
from orion.vlm.vqa import crop_region, inspection_report, stratified_subset  # noqa: E402


def _fake_clip(text_protos: torch.Tensor) -> ClipAnomaly:
    c = object.__new__(ClipAnomaly)           # skip model loading
    c._text_cache = {"widget": text_protos}
    return c


def _outputs(b: int, g: int, e: int = 8, d: int = 6, seed: int = 0) -> ClipOutputs:
    gen = torch.Generator().manual_seed(seed)
    n = g * g
    return ClipOutputs(F.normalize(torch.randn(b, e, generator=gen), dim=-1),
                       F.normalize(torch.randn(b, n, e, generator=gen), dim=-1),
                       [F.normalize(torch.randn(b, n, d, generator=gen), dim=-1) for _ in range(2)], g)


def test_language_scores_follow_the_anomalous_prototype():
    normal, anomalous = torch.eye(8)[0], torch.eye(8)[1]
    clip = _fake_clip(torch.stack([normal, anomalous]))
    enc = _outputs(2, 3)
    enc.image_embed = torch.stack([normal, anomalous])
    enc.dense_embed = torch.stack([normal.expand(9, 8), anomalous.expand(9, 8)])
    img, dense = clip.language_scores(enc, "widget")
    assert img[0] < 0.01 and img[1] > 0.99
    assert dense.shape == (2, 3, 3) and dense[1].min() > 0.99


def test_vision_map_is_zero_on_memory_and_high_elsewhere():
    shot = _outputs(1, 4, seed=1)
    mem = ClipAnomaly.build_memory([shot])
    same = ClipAnomaly.vision_map(shot, mem)
    assert torch.allclose(same, torch.zeros_like(same), atol=1e-6)
    other = _outputs(1, 4, seed=2)
    assert ClipAnomaly.vision_map(other, mem).mean() > 0.05


def test_shot_statistics_leave_one_out_and_single_shot_fallback():
    clip = _fake_clip(F.normalize(torch.randn(2, 8), dim=-1))
    shots = [_outputs(1, 4, seed=s) for s in range(3)]
    st = clip.shot_statistics(shots, "widget")
    assert st["vis_img"][1] > 0 and st["vis_pix"][1] > 0        # spread from leave-one-out maps
    one = clip.shot_statistics(shots[:1], "widget", mirrored=_outputs(1, 4, seed=9))
    assert one["lang_img"][1] == 1.0 and one["vis_img"][1] == 1.0  # undefined spread -> centring only
    assert one["vis_pix"][1] > 0


def test_upsample_shape():
    assert upsample(torch.rand(2, 14, 14), 224, sigma=2).shape == (2, 224, 224)


def test_stratified_subset_is_balanced_and_deterministic():
    y = np.r_[np.zeros(30), np.ones(70)].astype(int)
    a, b = stratified_subset(y, 10, seed=3), stratified_subset(y, 10, seed=3)
    assert np.array_equal(a, b) and (y[a] == 0).sum() == 10 and (y[a] == 1).sum() == 10


def test_crop_region_maps_box_to_image_coordinates():
    img = Image.new("RGB", (900, 900))
    crop = crop_region(img, [100, 100, 124, 124], map_size=224, pad=0.0, min_side=10)
    assert abs(crop.size[0] - 24 * 900 / 224) <= 2


def test_report_verdict_comes_from_the_calibrated_detector(tmp_path):
    p = tmp_path / "x.png"
    Image.new("RGB", (64, 64)).save(p)
    boxes = [{"box": [1, 2, 10, 12], "area": 90, "score": 3.0}]
    good = inspection_report("bottle", str(p), score=0.9, threshold=1.0, boxes=boxes, map_size=224, vlm=None)
    bad = inspection_report("bottle", str(p), score=1.1, threshold=1.0, boxes=boxes, map_size=224, vlm=None)
    assert good["decision"] == "good" and bad["decision"] == "defective"
    assert bad["regions"][0]["box_xyxy_map"] == [1, 2, 10, 12] and "vlm_description" not in bad
