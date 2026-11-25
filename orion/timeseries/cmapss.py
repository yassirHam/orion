"""NASA C-MAPSS turbofan data pipeline (O5.2).

File format (NASA readme): one row per engine cycle, 26 space-separated
columns = unit, cycle, 3 operational settings, 21 sensor channels. Training
trajectories run to failure; test trajectories stop before failure and
``RUL_FDxxx.txt`` gives the true RUL at the last test cycle.

Design choices (all fitted on training units only, never on test):

* **Operating conditions.** FD002/FD004 mix 6 flight regimes that shift every
  sensor far more than degradation does. Regimes are found by k-means on the
  3 settings of the training rows; each sensor is z-scored *per regime*.
  FD001/FD003 have one regime, so this reduces to a global z-score.
* **Informative sensors.** Channels with fewer than 3 distinct values inside
  a regime on training data are dropped (FD001 keeps the standard 14 of 21).
* **Target.** Piecewise-linear RUL capped at 125 cycles (Heimes 2008): early
  life is treated as "healthy", the usual convention that makes results
  comparable with the literature.
* **Leakage.** Validation = a seeded 20 % of training *units* (engines), never
  windows of the same engine on both sides.
* **Windows.** Length-W windows ending at every cycle; test engines are
  evaluated on their last window (official protocol). Trajectories shorter
  than W are left-padded with their first row.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

COLUMNS = ["unit", "cycle", "set1", "set2", "set3"] + [f"s{i}" for i in range(1, 22)]
SETTINGS = ["set1", "set2", "set3"]
SENSORS = [f"s{i}" for i in range(1, 22)]
N_CONDITIONS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}


def read_table(path: Path) -> np.ndarray:
    arr = np.loadtxt(path, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 26:
        raise ValueError(f"{path}: expected 26 columns, got {arr.shape}")
    return arr


@dataclass
class Normaliser:
    centers: np.ndarray          # [K, 3] regime centroids in settings space
    settings_scale: np.ndarray   # [3]
    mean: np.ndarray             # [K, n_sensors]
    std: np.ndarray              # [K, n_sensors]
    sensor_idx: np.ndarray       # kept sensor columns (indices into SENSORS)

    def regimes(self, settings: np.ndarray) -> np.ndarray:
        d = ((settings / self.settings_scale)[:, None, :] - self.centers[None]) ** 2
        return d.sum(-1).argmin(1)

    def transform(self, settings: np.ndarray, sensors: np.ndarray) -> np.ndarray:
        r = self.regimes(settings)
        x = sensors[:, self.sensor_idx]
        return ((x - self.mean[r]) / self.std[r]).astype(np.float32)


def fit_normaliser(settings: np.ndarray, sensors: np.ndarray, n_conditions: int, seed: int = 0,
                   min_unique: int = 3) -> Normaliser:
    """Fit regime clustering + per-regime z-scores on training rows.

    A channel is kept if it takes at least ``min_unique`` distinct values in
    every regime. A std/mean threshold does not work on C-MAPSS: s8 (~2388,
    std 0.07, informative) has a *smaller* relative std than s6 (21.6, two
    values, uninformative). Counting distinct values separates them cleanly
    (FD001: s1, s5, s10, s16, s18, s19 have 1 value, s6 has 2; s8 has 53).
    """
    from sklearn.cluster import KMeans

    scale = np.maximum(np.abs(settings).max(0), 1e-12)
    s = settings / scale
    if n_conditions > 1:
        km = KMeans(n_clusters=n_conditions, n_init=10, random_state=seed).fit(s)
        centers, regime = km.cluster_centers_, km.labels_
    else:
        centers, regime = s.mean(0, keepdims=True), np.zeros(len(s), dtype=int)
    k = centers.shape[0]
    mean = np.stack([sensors[regime == i].mean(0) for i in range(k)])
    std = np.stack([sensors[regime == i].std(0) for i in range(k)])
    uniq = np.stack([[len(np.unique(sensors[regime == i, j])) for j in range(sensors.shape[1])] for i in range(k)])
    keep = np.nonzero((uniq >= min_unique).all(0))[0]
    return Normaliser(centers, scale, mean[:, keep], np.maximum(std[:, keep], 1e-8), keep)


@dataclass
class Split:
    x: np.ndarray        # [N, W, F] float32
    y: np.ndarray        # [N] float32 (capped RUL)
    unit: np.ndarray     # [N] engine id


def _rul_targets(cycles: np.ndarray, cap: float) -> np.ndarray:
    return np.minimum(cycles.max() - cycles, cap).astype(np.float32)


def _windows(feat: np.ndarray, window: int, last_only: bool) -> np.ndarray:
    if len(feat) < window:
        feat = np.concatenate([np.repeat(feat[:1], window - len(feat), axis=0), feat])
    if last_only:
        return feat[-window:][None]
    view = np.lib.stride_tricks.sliding_window_view(feat, window, axis=0)  # [T-W+1, F, W]
    return np.ascontiguousarray(view.transpose(0, 2, 1))


@dataclass
class CMAPSS:
    subset: str
    train: Split
    val: Split
    test: Split          # last window per test engine, y = official true RUL (capped)
    test_rul_raw: np.ndarray
    normaliser: Normaliser
    feature_names: list[str]


def load_cmapss(root: str, subset: str, window: int = 30, rul_cap: float = 125.0,
                val_fraction: float = 0.2, seed: int = 0) -> CMAPSS:
    base = Path(root) / "cmapss"
    tr = read_table(base / f"train_{subset}.txt")
    te = read_table(base / f"test_{subset}.txt")
    rul = np.loadtxt(base / f"RUL_{subset}.txt", dtype=np.float64).reshape(-1)

    units = np.unique(tr[:, 0]).astype(int)
    rng = np.random.RandomState(seed)
    val_units = set(rng.choice(units, int(round(len(units) * val_fraction)), replace=False).tolist())
    fit_rows = ~np.isin(tr[:, 0].astype(int), list(val_units))

    norm = fit_normaliser(tr[fit_rows, 2:5], tr[fit_rows, 5:], N_CONDITIONS[subset], seed=seed)

    def build(table: np.ndarray, unit_ids, last_only: bool, true_rul: dict | None = None) -> Split:
        xs, ys, us = [], [], []
        for u in unit_ids:
            rows = table[table[:, 0] == u]
            feat = norm.transform(rows[:, 2:5], rows[:, 5:])
            w = _windows(feat, window, last_only)
            if true_rul is None:
                y = _rul_targets(rows[:, 1], rul_cap)
                y = y[-1:] if last_only else (y[window - 1:] if len(rows) >= window else y[-1:])
            else:
                y = np.array([min(true_rul[u], rul_cap)], dtype=np.float32)
            xs.append(w)
            ys.append(y)
            us.append(np.full(len(y), u))
        return Split(np.concatenate(xs), np.concatenate(ys).astype(np.float32), np.concatenate(us))

    fit_units = [u for u in units if u not in val_units]
    test_units = np.unique(te[:, 0]).astype(int)
    if len(test_units) != len(rul):
        raise ValueError(f"{subset}: {len(test_units)} test engines but {len(rul)} RUL values")
    true = {int(u): float(r) for u, r in zip(test_units, rul, strict=True)}
    data = CMAPSS(
        subset=subset,
        train=build(tr, fit_units, last_only=False),
        val=build(tr, sorted(val_units), last_only=False),
        test=build(te, test_units, last_only=True, true_rul=true),
        test_rul_raw=rul.astype(np.float32),
        normaliser=norm,
        feature_names=[SENSORS[i] for i in norm.sensor_idx],
    )
    assert not set(data.train.unit) & set(data.val.unit), "unit leakage between train and validation"
    return data


def rmse(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(p) - np.asarray(y)) ** 2)))


def phm08_score(y: np.ndarray, p: np.ndarray) -> float:
    """PHM08 challenge score: late predictions (d > 0) are penalised harder."""
    d = np.asarray(p, dtype=np.float64) - np.asarray(y, dtype=np.float64)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)))
