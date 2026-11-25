"""PatchCore-style memory-bank anomaly detector (O2.3).

Reference: Roth et al., "Towards Total Recall in Industrial Anomaly
Detection", CVPR 2022. Implementation choices follow the paper and the
anomalib reference implementation:

* memory bank = locally aggregated patch descriptors of *normal* images only;
* bank reduced with **greedy k-center coreset** selection on a seeded random
  Gaussian projection (Johnson–Lindenstrauss) — the seed is the only source of
  randomness in the method, so multi-seed runs measure coreset variance;
* patch score = distance to the nearest memory descriptor;
* image score = max patch score, optionally **re-weighted** by how isolated
  the matched memory descriptor is among its ``b`` neighbours (paper eq. 7).

Descriptors may be L2-normalised first (``normalize=True``), which turns the
Euclidean kNN into a cosine kNN — the right metric for ViT tokens.

The detector is backbone-agnostic: it consumes ``[N,D,h,w]`` feature grids.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F


@dataclass
class PatchCoreConfig:
    coreset_ratio: float = 0.1
    projection_dim: int = 128
    num_neighbors: int = 9
    normalize: bool = False
    image_score: str = "reweighted"   # reweighted | max | topk
    topk_fraction: float = 0.01
    query_chunk: int = 2048


@dataclass
class FitStats:
    n_patches: int = 0
    bank_size: int = 0
    coreset_seconds: float = 0.0
    extra: dict = field(default_factory=dict)


def _flatten(feats: torch.Tensor) -> torch.Tensor:
    """[N,D,h,w] -> [N*h*w, D] (row-major over images, then positions)."""
    n, d, h, w = feats.shape
    return feats.permute(0, 2, 3, 1).reshape(n * h * w, d)


def greedy_coreset(x: torch.Tensor, n_select: int, projection_dim: int, seed: int) -> torch.Tensor:
    """Greedy k-center selection; returns indices into ``x`` (length ``n_select``).

    Uses the ||a||^2 + ||b||^2 - 2ab expansion so each iteration is one
    mat-vec over the (projected) bank instead of materialising differences.
    The loop runs in NumPy: on CPU the iteration is memory-bound and NumPy's
    in-place ufuncs are ~2x faster than the equivalent torch ops (measured
    12 ms vs 26 ms per iteration for 150k x 128).
    """
    import numpy as np

    n, d = x.shape
    n_select = max(1, min(n_select, n))
    if n_select == n:
        return torch.arange(n)
    gen = torch.Generator().manual_seed(seed)
    if projection_dim and projection_dim < d:
        proj = torch.randn(d, projection_dim, generator=gen) / math.sqrt(projection_dim)
        z = (x @ proj).numpy()
    else:
        z = x.numpy().copy()
    z = np.ascontiguousarray(z, dtype=np.float32)
    sq = np.einsum("ij,ij->i", z, z)
    start = int(torch.randint(n, (1,), generator=gen).item())
    selected = np.empty(n_select, dtype=np.int64)
    selected[0] = start
    min_d = sq - 2.0 * (z @ z[start]) + sq[start]
    d_new = np.empty_like(min_d)
    for i in range(1, n_select):
        idx = int(min_d.argmax())
        selected[i] = idx
        np.matmul(z, z[idx], out=d_new)
        d_new *= -2.0
        d_new += sq
        d_new += sq[idx]
        np.minimum(min_d, d_new, out=min_d)
    return torch.from_numpy(selected)


class PatchCore:
    def __init__(self, cfg: PatchCoreConfig | None = None, seed: int = 0):
        self.cfg = cfg or PatchCoreConfig()
        self.seed = seed
        self.memory: torch.Tensor | None = None
        self.grid: tuple[int, int] | None = None
        self.stats = FitStats()

    # ------------------------------------------------------------------ fit
    def _prep(self, flat: torch.Tensor) -> torch.Tensor:
        flat = flat.float()
        return F.normalize(flat, dim=1) if self.cfg.normalize else flat

    def fit(self, feats: torch.Tensor) -> "PatchCore":
        """Build the memory bank from normal-image features ``[N,D,h,w]``."""
        self.grid = tuple(feats.shape[-2:])
        flat = self._prep(_flatten(feats))
        n_sel = int(math.ceil(flat.shape[0] * self.cfg.coreset_ratio))
        t0 = time.perf_counter()
        idx = greedy_coreset(flat, n_sel, self.cfg.projection_dim, self.seed)
        self.stats = FitStats(
            n_patches=int(flat.shape[0]), bank_size=int(idx.numel()),
            coreset_seconds=round(time.perf_counter() - t0, 2),
        )
        self.memory = flat[idx].contiguous()
        return self

    # ---------------------------------------------------------------- score
    def _nn(self, q: torch.Tensor, k: int = 1) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.memory is not None, "call fit() first"
        dists, idxs = [], []
        for chunk in torch.split(q, self.cfg.query_chunk):
            d = torch.cdist(chunk, self.memory, compute_mode="use_mm_for_euclid_dist")
            v, i = torch.topk(d, k, dim=1, largest=False)
            dists.append(v)
            idxs.append(i)
        return torch.cat(dists), torch.cat(idxs)

    def predict(self, feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(image_scores [N], patch_scores [N,h,w])``."""
        n, _, h, w = feats.shape
        q = self._prep(_flatten(feats))
        dist, idx = self._nn(q, 1)
        patch = dist[:, 0].reshape(n, h * w)
        nn_idx = idx[:, 0].reshape(n, h * w)
        mode = self.cfg.image_score
        if mode == "max":
            img = patch.max(1).values
        elif mode == "topk":
            k = max(1, int(round(h * w * self.cfg.topk_fraction)))
            img = patch.topk(k, dim=1).values.mean(1)
        elif mode == "reweighted":
            img = self._reweighted(q.reshape(n, h * w, -1), patch, nn_idx)
        else:
            raise ValueError(f"unknown image_score '{mode}'")
        return img, patch.reshape(n, h, w)

    def _reweighted(self, q: torch.Tensor, patch: torch.Tensor, nn_idx: torch.Tensor) -> torch.Tensor:
        """PatchCore eq. 7 (anomalib formulation)."""
        assert self.memory is not None
        b = min(self.cfg.num_neighbors, self.memory.shape[0])
        arg = patch.argmax(1)
        rows = torch.arange(patch.shape[0])
        s_star = patch[rows, arg]
        if b <= 1:
            return s_star
        q_star = q[rows, arg]                          # [N,D] most anomalous test patch
        m_star = self.memory[nn_idx[rows, arg]]        # [N,D] its nearest memory patch
        _, support = self._nn(m_star, b)               # neighbours of m* in the bank (incl. itself)
        d = torch.linalg.norm(q_star[:, None, :] - self.memory[support], dim=2)  # [N,b]
        weight = 1.0 - torch.softmax(d, dim=1)[:, 0]
        return weight * s_star


def anomaly_maps(patch_scores: torch.Tensor, out_size: int, sigma: float = 4.0) -> torch.Tensor:
    """Patch grid ``[N,h,w]`` -> pixel maps ``[N,S,S]`` (bilinear + Gaussian blur)."""
    from torchvision.transforms.functional import gaussian_blur

    maps = F.interpolate(patch_scores[:, None], size=(out_size, out_size), mode="bilinear",
                         align_corners=False)
    if sigma > 0:
        k = 2 * int(4 * sigma + 0.5) + 1
        maps = gaussian_blur(maps, kernel_size=[k, k], sigma=[sigma, sigma])
    return maps[:, 0]
