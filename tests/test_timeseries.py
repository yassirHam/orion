"""Tests for the C-MAPSS pipeline and RUL models (synthetic engines, no download)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.timeseries.cmapss import fit_normaliser, load_cmapss, phm08_score, rmse  # noqa: E402
from orion.timeseries.models import build_rul_model  # noqa: E402


def _write_fake(root: Path, subset: str = "FD001", n_train: int = 10, n_test: int = 4, regimes: int = 1):
    rng = np.random.RandomState(0)
    d = root / "cmapss"
    d.mkdir(parents=True, exist_ok=True)
    offsets = rng.rand(max(regimes, 1), 21) * 100

    def engine(u, life, stop=None):
        rows = []
        for c in range(1, (stop or life) + 1):
            r = rng.randint(regimes) if regimes > 1 else 0
            settings = np.array([r * 10.0, r * 0.1, 100.0])
            health = c / life
            s = offsets[r] + rng.randn(21) * 0.05
            s[1] += 5 * health            # degrading sensor s2
            s[0] = 518.67                 # constant sensor s1
            s[4] = 14.62                  # constant sensor s5
            rows.append(np.r_[u, c, settings, s])
        return rows

    tr = sum((engine(u, rng.randint(80, 140)) for u in range(1, n_train + 1)), [])
    lives = [rng.randint(80, 140) for _ in range(n_test)]
    stops = [rng.randint(20, lv - 5) for lv in lives]
    te = sum((engine(u, lv, st) for u, (lv, st) in enumerate(zip(lives, stops, strict=True), start=1)), [])
    np.savetxt(d / f"train_{subset}.txt", np.array(tr), fmt="%.4f")
    np.savetxt(d / f"test_{subset}.txt", np.array(te), fmt="%.4f")
    np.savetxt(d / f"RUL_{subset}.txt", np.array([lv - st for lv, st in zip(lives, stops, strict=True)]), fmt="%d")
    return lives, stops


def test_pipeline_shapes_targets_and_unit_split(tmp_path):
    lives, stops = _write_fake(tmp_path)
    d = load_cmapss(str(tmp_path), "FD001", window=15, rul_cap=125, val_fraction=0.2, seed=0)
    assert "s1" not in d.feature_names and "s5" not in d.feature_names and "s2" in d.feature_names
    assert d.train.x.shape[1:] == (15, len(d.feature_names))
    assert not set(d.train.unit) & set(d.val.unit)
    assert len(set(d.val.unit)) == 2
    assert d.train.y.max() <= 125 and d.train.y.min() == 0      # each training engine ends at failure
    assert d.test.x.shape[0] == 4
    expected = np.minimum(np.array(lives) - np.array(stops), 125)
    assert np.allclose(d.test.y, expected)


def test_normaliser_is_fitted_on_training_units_only(tmp_path):
    _write_fake(tmp_path)
    a = load_cmapss(str(tmp_path), "FD001", window=15, seed=0)
    b = load_cmapss(str(tmp_path), "FD001", window=15, seed=1)
    # different validation units -> different fitted statistics
    assert not np.allclose(a.normaliser.mean, b.normaliser.mean)
    assert abs(float(a.train.x[..., 0].mean())) < 0.2   # roughly standardised on its own fit set


def test_regime_normalisation_removes_operating_condition_offsets():
    rng = np.random.RandomState(0)
    regime = rng.randint(3, size=3000)
    settings = np.stack([regime * 10.0, regime * 0.1, np.full(3000, 100.0)], 1)
    sensors = (regime[:, None] * 50.0 + rng.randn(3000, 4)).astype(np.float64)
    norm = fit_normaliser(settings, sensors, n_conditions=3)
    z = norm.transform(settings, sensors)
    for r in range(3):
        assert np.allclose(z[regime == r].mean(0), 0, atol=0.1)
        assert np.allclose(z[regime == r].std(0), 1, atol=0.1)


def test_short_test_trajectories_are_padded(tmp_path):
    _write_fake(tmp_path)
    d = load_cmapss(str(tmp_path), "FD001", window=60, seed=0)   # longer than some test runs
    assert d.test.x.shape[1] == 60


def test_metrics():
    assert rmse(np.array([10, 20]), np.array([13, 16])) == pytest.approx(np.sqrt((9 + 16) / 2))
    # late prediction (d=+10) costs more than early prediction (d=-10)
    assert phm08_score(np.array([50]), np.array([60])) > phm08_score(np.array([50]), np.array([40]))
    assert phm08_score(np.array([5.0]), np.array([5.0])) == 0.0


@pytest.mark.parametrize("name", ["lstm", "tcn", "transformer"])
def test_models_encode_and_learn(name):
    torch.manual_seed(0)
    x = torch.randn(256, 20, 6)
    y = 50 + 20 * x[:, -5:, 0].mean(1)          # target depends on the recent past
    model = build_rul_model(name, 6, 20)
    assert model.encode(x[:4]).shape == (4, model.embed_dim)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    first = None
    for _ in range(150):
        opt.zero_grad()
        loss = torch.nn.functional.mse_loss(model(x), y)
        loss.backward()
        opt.step()
        first = first or loss.item()
    assert loss.item() < 0.2 * first


def test_tcn_is_causal_and_covers_the_window():
    m = build_rul_model("tcn", 3, 30).eval()
    assert m.receptive_field >= 30
    x = torch.randn(1, 30, 3)
    x2 = x.clone()
    x2[:, -1] += 10.0                               # change only the last step
    h1, h2 = m.blocks(m.inp(x.transpose(1, 2))), m.blocks(m.inp(x2.transpose(1, 2)))
    assert torch.allclose(h1[..., :-1], h2[..., :-1], atol=1e-5), "future must not leak into the past"
