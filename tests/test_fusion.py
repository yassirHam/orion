"""Tests for Month-2 fusion, geometry, bootstrap and the 3D-ADAM split protocol."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.fusion.adam3d import load_adam  # noqa: E402
from orion.fusion.geometry import is_depth_only, normal_image  # noqa: E402
from orion.fusion.stats import paired_bootstrap  # noqa: E402
from orion.fusion.strategies import Calib, early_fusion_features, late_fusion  # noqa: E402
from orion.vision.metrics import image_auroc  # noqa: E402


# ---------------------------------------------------------------- strategies
def test_calibration_standardises_with_normal_statistics_only():
    cal = Calib.from_normal(np.array([1.0, 2.0, 3.0]), np.zeros((3, 4, 4)) + 5.0)
    assert cal.z_img(np.array([2.0]))[0] == pytest.approx(0.0)
    assert cal.z_img(np.array([2.0 + cal.img_std]))[0] == pytest.approx(1.0)


def test_late_fusion_recovers_anomaly_visible_in_one_modality():
    rng = np.random.RandomState(0)
    y = np.r_[np.zeros(50), np.ones(50)].astype(int)
    a = rng.randn(100) + 0.0 * y        # modality A blind to the defect
    b = rng.randn(100) * 10 + 30 * y    # modality B sees it, on a very different scale
    maps = np.zeros((100, 2, 2))
    ca = Calib.from_normal(rng.randn(200), maps)
    cb = Calib.from_normal(rng.randn(200) * 10, maps)
    fused_max, _ = late_fusion(a, maps, ca, b, maps, cb, "late_max")
    fused_mean, _ = late_fusion(a, maps, ca, b, maps, cb, "late_mean")
    assert image_auroc(y, a) < 0.7
    # Both fusions recover the anomaly despite the 10x scale mismatch (thanks
    # to calibration). Mean fusion is diluted by the blind modality's noise
    # (signal/noise drops by ~sqrt(2)); max fusion keeps most of it.
    assert image_auroc(y, fused_max) > 0.9
    assert image_auroc(y, fused_mean) > 0.8
    assert image_auroc(y, fused_max) > image_auroc(y, fused_mean)


def test_confidence_fusion_ignores_geometry_where_depth_is_missing():
    maps_a = np.zeros((1, 2, 2))
    maps_b = np.full((1, 2, 2), 100.0)
    cal = Calib(0.0, 1.0, 0.0, 1.0)
    valid = np.array([[[1.0, 0.0], [1.0, 0.0]]])
    _, pix = late_fusion(np.zeros(1), maps_a, cal, np.zeros(1), maps_b, cal, "late_confidence", valid)
    assert pix[0, 0, 1] == 0.0 and pix[0, 0, 0] == pytest.approx(50.0)


def test_early_fusion_balances_modalities():
    a = torch.randn(2, 8, 4, 4) * 1000
    b = torch.randn(2, 4, 2, 2) * 0.001
    f = early_fusion_features(a, b)
    assert f.shape == (2, 12, 4, 4)
    assert torch.allclose(f[:, :8].norm(dim=1), torch.ones(2, 4, 4), atol=1e-5)
    assert torch.allclose(f[:, 8:].norm(dim=1), torch.ones(2, 4, 4), atol=1e-5)


# ---------------------------------------------------------------- bootstrap
def test_paired_bootstrap_detects_a_real_improvement():
    rng = np.random.RandomState(1)
    y = np.r_[np.zeros(60), np.ones(60)].astype(int)
    weak = rng.randn(120) + 0.5 * y
    strong = rng.randn(120) + 2.5 * y
    res = paired_bootstrap(lambda i: image_auroc(y[i], strong[i]) - image_auroc(y[i], weak[i]), 120, n_boot=300)
    assert res["diff"] > 0.2 and res["ci95"][0] > 0 and res["p_le_0"] < 0.01
    same = paired_bootstrap(lambda i: image_auroc(y[i], weak[i]) - image_auroc(y[i], weak[i]), 120, n_boot=50)
    assert same["diff"] == 0.0


# ----------------------------------------------------------------- geometry
def test_depth_normals_follow_a_tilted_plane():
    h = w = 64
    u = np.linspace(0, 1, w)[None, :].repeat(h, 0)
    z = 0.2 + 0.05 * u                           # depth increases along +u
    depth = np.repeat(z[..., None], 3, axis=2).astype(np.float32)
    assert is_depth_only(depth)
    img, valid = normal_image(depth, size=32, smooth=0, slope_gain=200)
    n = img[8:24, 8:24] * 2 - 1
    assert (n[..., 0] < -0.05).all(), "normal must tilt against the depth gradient"
    assert np.allclose(n[..., 1], 0, atol=1e-3)
    assert valid[8:24, 8:24].min() > 0.99


def test_invalid_depth_is_neutral_and_flagged():
    depth = np.zeros((32, 32, 3), np.float32)
    depth[:, :16] = 0.3
    img, valid = normal_image(depth, size=32, smooth=0)
    assert valid[:, 20:].max() == 0.0
    assert np.allclose(img[:, 20:], 0.5)


# ------------------------------------------------------------ split protocol
def _fake_adam(root: Path):
    def put(split, name, defect=False):
        for kind, ext in (("rgb", "png"), ("xyz", "tiff"), ("ground_truth", "png")):
            d = root / "part" / split / kind
            d.mkdir(parents=True, exist_ok=True)
            if kind == "xyz":
                import tifffile

                tifffile.imwrite(d / f"{name}.{ext}", np.full((8, 8, 3), 0.3, np.float32))
            else:
                Image.fromarray(np.zeros((8, 8, 3) if kind == "rgb" else (8, 8), np.uint8)).save(d / f"{name}.{ext}")

    for i in range(10):
        for v in "ABD":
            put("train/good", f"{i:03d}_{v}")
        put("validation/good", f"{i:03d}_C")
    for i in range(5):
        put("test/cut", f"{i:03d}", defect=True)


def test_instance_split_never_shares_a_part_between_splits(tmp_path):
    pytest.importorskip("tifffile")
    _fake_adam(tmp_path)
    fit, cal, test = load_adam(str(tmp_path), "part", "instance_split", seed=0)
    inst = lambda xs: {s.instance for s in xs if s.label == 0}  # noqa: E731
    assert not (inst(fit) & inst(test)) and not (inst(cal) & inst(test)) and not (inst(fit) & inst(cal))
    # all four views of a test part are in test
    for i in inst(test):
        assert sum(s.instance == i and s.label == 0 for s in test) == 4
    assert sum(s.label for s in test) == 5


def test_official_protocol_exposes_the_view_leak(tmp_path):
    pytest.importorskip("tifffile")
    _fake_adam(tmp_path)
    fit, _, test = load_adam(str(tmp_path), "part", "official", seed=0)
    leaked = {s.instance for s in fit} & {s.instance for s in test if s.label == 0}
    assert leaked, "the release's validation views belong to training parts"
