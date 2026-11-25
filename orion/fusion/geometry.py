"""Depth / point map -> 2D geometry modality (O4.2).

A frozen ImageNet CNN cannot read raw depth, but it reads *shape* well when
the surface orientation is rendered as an image: each pixel's unit normal
(nx, ny, nz) mapped to RGB = (n + 1) / 2. Normals ignore the absolute
distance of the part from the sensor and light up the defect types of
additive manufacturing (bulges, cuts, under/over-extrusion), which change
local orientation more than colour.

Data note: in the 3D-ADAM anomalib release the ``xyz/*.tiff`` files hold the
*same normalised depth value in all three channels* (checked: identical
channels, range ~0.05-0.53), not an organised X/Y/Z point map. Normals are
therefore computed from the depth gradient, n ~ (-k dz/du, -k dz/dv, 1),
with one fixed slope gain ``k`` for every image (so maps are comparable).
If a true organised point map is supplied (channels differ), the exact
cross-product normal is used instead.

Invalid sensor pixels (depth == 0) get a neutral normal and are reported in a
validity map so fusion can down-weight the geometry branch there.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


def _pool_valid(xyz: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Average-pool only valid points to size x size (denoises the map)."""
    t = torch.from_numpy(np.ascontiguousarray(xyz)).permute(2, 0, 1)[None]   # [1,3,H,W]
    valid = (t[:, 2:3] > 0).float()
    num = F.adaptive_avg_pool2d(t * valid, size)
    den = F.adaptive_avg_pool2d(valid, size)
    pooled = (num / den.clamp_min(1e-6)) * (den > 0.25)
    return pooled[0].permute(1, 2, 0).numpy(), den[0, 0].numpy()


def _smooth(p: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return p
    t = torch.from_numpy(p).permute(2, 0, 1)[None]
    v = torch.from_numpy((p[..., 2] > 0).astype(np.float32))[None, None]
    k = 2 * radius + 1
    t = F.avg_pool2d(t * v, k, 1, radius) / F.avg_pool2d(v, k, 1, radius).clamp_min(1e-6)
    return t[0].permute(1, 2, 0).numpy() * (p[..., 2:3] > 0)


def is_depth_only(xyz: np.ndarray) -> bool:
    v = xyz[..., 2] > 0
    return bool(v.any() and np.allclose(xyz[..., 0][v], xyz[..., 2][v]) and np.allclose(xyz[..., 1][v], xyz[..., 2][v]))


def normal_image(xyz: np.ndarray, size: int = 256, smooth: int = 1,
                 slope_gain: float = 200.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (normals rendered as float HxWx3 in [0,1], valid fraction HxW)."""
    p, valid_frac = _pool_valid(xyz, size)
    p = _smooth(p, smooth)
    valid = p[..., 2] > 0
    if is_depth_only(xyz):
        z = p[..., 2]
        dzdu = np.zeros_like(z)
        dzdv = np.zeros_like(z)
        dzdu[:, 1:-1] = (z[:, 2:] - z[:, :-2]) / 2
        dzdv[1:-1, :] = (z[2:, :] - z[:-2, :]) / 2
        # gradients across the part boundary are sensor artefacts, not shape
        edge = np.zeros_like(valid)
        edge[:, 1:-1] |= ~valid[:, 2:] | ~valid[:, :-2]
        edge[1:-1, :] |= ~valid[2:, :] | ~valid[:-2, :]
        dzdu[edge] = 0.0
        dzdv[edge] = 0.0
        n = np.stack([-slope_gain * dzdu, -slope_gain * dzdv, np.ones_like(z)], axis=-1)
    else:
        dx = np.zeros_like(p)
        dy = np.zeros_like(p)
        dx[:, 1:-1] = p[:, 2:] - p[:, :-2]
        dy[1:-1, :] = p[2:, :] - p[:-2, :]
        n = np.cross(dx, dy)
        n = n * np.where(n[..., 2:3] < 0, -1.0, 1.0)
    norm = np.linalg.norm(n, axis=-1, keepdims=True)
    ok = valid & (norm[..., 0] > 1e-12)
    n = np.where(ok[..., None], n / np.maximum(norm, 1e-12), 0.0)
    img = (n + 1.0) / 2.0
    img[~ok] = 0.5                                                   # neutral grey
    return img.astype(np.float32), (valid_frac * ok).astype(np.float32)
