"""Real MVTec AD loading with pixel masks (O2.1).

Differences from the Sprint-1 loader (``orion.data``):

* ground-truth masks are loaded and transformed with *exactly* the same
  geometry as the image (resize + centre crop, nearest-neighbour for masks),
  so pixel metrics are computed in a consistent frame;
* the task is framed the way the dataset was designed — **one-class**: the
  model only ever sees ``train/good``. A deterministic slice of ``train/good``
  is held out as a *normal-only validation set*; it is used to calibrate
  thresholds and to normalise scores (needed for fusion), never to fit the
  memory bank. No defective image is used for anything except final testing.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from ..data import GOOD, DEFECT, assert_no_leakage, dataset_version  # re-export for callers

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

__all__ = [
    "GOOD", "DEFECT", "MVTecSample", "load_mvtec", "split_normal_validation",
    "MVTecDataset", "assert_no_leakage", "dataset_version",
]


@dataclass(frozen=True)
class MVTecSample:
    path: str
    label: int                 # 0 good, 1 defective
    defect_type: str           # "good" or defect folder name
    mask_path: str | None      # None for good images (all-zero mask)


def _images(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"})


def load_mvtec(root: str, category: str) -> tuple[list[MVTecSample], list[MVTecSample]]:
    """Return ``(train_good, test)`` for one category in the official layout."""
    base = Path(root) / category
    if not (base / "train" / "good").is_dir():
        raise FileNotFoundError(
            f"{base} is not an MVTec AD category; run `python -m scripts.download_mvtec "
            f"--categories {category}` first"
        )
    train = [MVTecSample(str(p), GOOD, "good", None) for p in _images(base / "train" / "good")]
    test: list[MVTecSample] = []
    for sub in sorted(d for d in (base / "test").iterdir() if d.is_dir()):
        for p in _images(sub):
            if sub.name == "good":
                test.append(MVTecSample(str(p), GOOD, "good", None))
            else:
                mask = base / "ground_truth" / sub.name / f"{p.stem}_mask.png"
                if not mask.exists():
                    raise FileNotFoundError(f"missing mask {mask}")
                test.append(MVTecSample(str(p), DEFECT, sub.name, str(mask)))
    return train, test


def split_normal_validation(
    train_good: list[MVTecSample], fraction: float, seed: int = 0
) -> tuple[list[MVTecSample], list[MVTecSample]]:
    """Deterministically hold out ``fraction`` of the normal training images.

    The split depends only on the sorted file list and ``seed`` (fixed to 0 by
    default so that different *experiment* seeds share the same calibration set
    and are directly comparable).
    """
    if not 0.0 <= fraction < 1.0:
        raise ValueError("fraction must be in [0, 1)")
    items = sorted(train_good, key=lambda s: s.path)
    rng = np.random.RandomState(seed)
    order = rng.permutation(len(items))
    n_val = int(round(len(items) * fraction))
    val_idx = set(order[:n_val].tolist())
    fit = [s for i, s in enumerate(items) if i not in val_idx]
    val = [s for i, s in enumerate(items) if i in val_idx]
    assert_no_leakage(fit, val)
    return fit, val


def load_image_and_mask(
    sample: MVTecSample, resize: int, crop: int, mask_size: int | None = None,
    mean: tuple = IMAGENET_MEAN, std: tuple = IMAGENET_STD,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Load one sample as (normalised image [3,crop,crop], binary mask [S,S]).

    ``mask_size`` (default ``crop``) lets models with different input
    resolutions be evaluated in one common pixel frame: the mask undergoes the
    same resize/centre-crop geometry, scaled by ``mask_size / crop``.
    """
    s = mask_size or crop
    img = Image.open(sample.path).convert("RGB")
    img = TF.resize(img, [resize, resize], interpolation=InterpolationMode.BILINEAR, antialias=True)
    img = TF.center_crop(img, [crop, crop])
    x = TF.normalize(TF.to_tensor(img), mean, std)
    if sample.mask_path is None:
        m = torch.zeros(s, s, dtype=torch.uint8)
    else:
        mask_resize = int(round(resize * s / crop))
        mask = Image.open(sample.mask_path).convert("L")
        mask = TF.resize(mask, [mask_resize, mask_resize], interpolation=InterpolationMode.NEAREST)
        mask = TF.center_crop(mask, [s, s])
        m = (torch.from_numpy(np.array(mask)) > 127).to(torch.uint8)
    return x, m


class MVTecDataset(Dataset):
    def __init__(self, samples: list[MVTecSample], resize: int = 256, crop: int = 224,
                 mask_size: int | None = None):
        self.samples = samples
        self.resize = resize
        self.crop = crop
        self.mask_size = mask_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        x, m = load_image_and_mask(s, self.resize, self.crop, self.mask_size)
        return x, m, s.label, idx


def denormalize(x: torch.Tensor) -> np.ndarray:
    """[3,H,W] normalised tensor -> uint8 HxWx3 for visualisation."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    img = (x.cpu() * std + mean).clamp(0, 1)
    return (img.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
