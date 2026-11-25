"""Fusion strategies (O4.3).

Late fusion needs the two modalities' scores on a common scale. They are
standardised with statistics of a *normal calibration split* (never test):
z = (s - mean_cal) / std_cal, separately for image scores and pixel maps.

* ``late_mean``        z_rgb + z_3d (averaged)
* ``late_max``         max(z_rgb, z_3d)  - an anomaly visible in either modality
* ``late_confidence``  per pixel, the geometry z-score is weighted by the
                       fraction of valid depth under that pixel (missing 3D
                       data falls back to RGB instead of contributing noise)
* ``early``            L2-normalised RGB and geometry patch descriptors are
                       concatenated and a single memory bank is built
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class Calib:
    img_mean: float
    img_std: float
    pix_mean: float
    pix_std: float

    @classmethod
    def from_normal(cls, img_scores: np.ndarray, maps: np.ndarray) -> "Calib":
        return cls(float(img_scores.mean()), float(img_scores.std() + 1e-8),
                   float(maps.mean()), float(maps.std() + 1e-8))

    def z_img(self, s: np.ndarray) -> np.ndarray:
        return (s - self.img_mean) / self.img_std

    def z_pix(self, m: np.ndarray) -> np.ndarray:
        return (m - self.pix_mean) / self.pix_std


def late_fusion(img_a, maps_a, cal_a: Calib, img_b, maps_b, cal_b: Calib, mode: str,
                valid: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    za, zb = cal_a.z_img(img_a), cal_b.z_img(img_b)
    pa, pb = cal_a.z_pix(maps_a), cal_b.z_pix(maps_b)
    if mode == "late_mean":
        return (za + zb) / 2, (pa + pb) / 2
    if mode == "late_max":
        return np.maximum(za, zb), np.maximum(pa, pb)
    if mode == "late_confidence":
        if valid is None:
            raise ValueError("late_confidence needs the depth-validity maps")
        w = np.clip(valid, 0.0, 1.0)
        pix = (pa + w * pb) / (1.0 + w)
        # image score: same weighting at the image level (mean validity)
        wi = w.reshape(w.shape[0], -1).mean(1)
        return (za + wi * zb) / (1.0 + wi), pix
    raise ValueError(f"unknown fusion mode {mode}")


def early_fusion_features(f_a: torch.Tensor, f_b: torch.Tensor) -> torch.Tensor:
    """Concatenate per-patch L2-normalised descriptors of two modalities.

    Normalising each modality first gives both equal weight in the Euclidean
    kNN regardless of their raw feature magnitudes.
    """
    if f_a.shape[-2:] != f_b.shape[-2:]:
        f_b = F.interpolate(f_b, size=f_a.shape[-2:], mode="bilinear", align_corners=False)
    return torch.cat([F.normalize(f_a, dim=1), F.normalize(f_b, dim=1)], dim=1)
