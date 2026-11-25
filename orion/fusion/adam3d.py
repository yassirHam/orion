"""3D-ADAM loading for the RGB + 3D fusion study (O4.1).

Layout (anomalib release of 3D-ADAM, MVTec 3D-AD conventions)::

    <root>/<category>/train/good/{rgb,xyz,ground_truth}/<id>_<view>.{png,tiff}
    <root>/<category>/validation/good/{rgb,xyz,ground_truth}/<id>_C.{png,tiff}
    <root>/<category>/test/<defect>/{rgb,xyz,ground_truth}/<nnn>.{png,tiff}

RGB / depth registration (checked, see docs/fusion.md)
-----------------------------------------------------
The RGB image and the depth map of this release are **not pixel-registered**:
rendered side by side, the depth map shows the perforated fixture plate at a
different scale and position, and the part does not coincide with the RGB
part. The release ships no camera intrinsics/extrinsics to register them.
Consequences: the defect masks (drawn on RGB) are valid for the RGB branch
only, early (feature-level) and pixel-level fusion are not possible, and the
fusion study on this data is restricted to **image-level** late fusion. Each
branch uses its own crop: a centre crop for RGB (the rig centres the part),
the valid-depth ROI for depth.

Leakage found in the release and how it is handled
--------------------------------------------------
``validation/good/000_C`` is view C of the *same printed part* whose views
A, B, D are ``train/good/000_{A,B,D}``. Training on train/good and testing
normals on validation/good would score a normal part the model has already
seen from other angles (optimistic false-positive rate). Dropping the
overlapping instances from training leaves 0-6 training images per category,
so instead every defect-free image (train + validation) is pooled and split
**by part instance**:

* ``fit``          ~60 % of instances (all their views) -> memory banks
* ``calibration``  ~15 % of instances -> score normalisation, thresholds
* ``test normal``  ~25 % of instances (all views), never seen in any form
* ``test defect``  every ``test/<defect>`` image (distinct defective parts)

``protocol="official"`` reproduces the leaky release split for comparison.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

GOOD, DEFECT = 0, 1


@dataclass(frozen=True)
class AdamSample:
    rgb: str
    xyz: str
    mask: str | None
    label: int
    defect_type: str
    instance: str


def _samples(folder: Path, label: int, defect: str) -> list[AdamSample]:
    out = []
    for rgb in sorted((folder / "rgb").glob("*.png")):
        xyz = folder / "xyz" / f"{rgb.stem}.tiff"
        gt = folder / "ground_truth" / rgb.name
        if not xyz.exists():
            raise FileNotFoundError(xyz)
        out.append(AdamSample(str(rgb), str(xyz), str(gt) if gt.exists() else None, label, defect,
                              rgb.stem.split("_")[0] if label == GOOD else f"{defect}/{rgb.stem}"))
    return out


def load_adam(root: str, category: str, protocol: str = "instance_split", seed: int = 0,
              fractions: tuple[float, float, float] = (0.6, 0.15, 0.25)):
    """Return (fit, calibration, test) sample lists."""
    base = Path(root) / category
    if not (base / "train" / "good" / "rgb").is_dir():
        raise FileNotFoundError(f"{base}: run `python -m scripts.download_3d --categories {category}`")
    train = _samples(base / "train" / "good", GOOD, "good")
    val = _samples(base / "validation" / "good", GOOD, "good")
    defects: list[AdamSample] = []
    for d in sorted(p for p in (base / "test").iterdir() if p.is_dir()):
        defects += _samples(d, DEFECT, d.name)

    rng = np.random.RandomState(seed)
    if protocol == "instance_split":
        normals = train + val
        instances = rng.permutation(sorted({s.instance for s in normals})).tolist()
        n = len(instances)
        n_fit = int(round(n * fractions[0]))
        n_cal = max(1, int(round(n * fractions[1])))
        fit_ids, cal_ids = set(instances[:n_fit]), set(instances[n_fit:n_fit + n_cal])
        test_ids = set(instances[n_fit + n_cal:])
        fit = [s for s in normals if s.instance in fit_ids]
        cal = [s for s in normals if s.instance in cal_ids]
        test = [s for s in normals if s.instance in test_ids] + defects
        assert not (fit_ids & test_ids or cal_ids & test_ids or fit_ids & cal_ids), "instance leakage"
    elif protocol == "official":
        instances = rng.permutation(sorted({s.instance for s in train})).tolist()
        cal_ids = set(instances[:max(1, int(round(len(instances) * fractions[1])))])
        fit = [s for s in train if s.instance not in cal_ids]
        cal = [s for s in train if s.instance in cal_ids]
        test = val + defects
    else:
        raise ValueError(f"unknown protocol {protocol}")
    paths = [s.rgb for s in fit + cal + test]
    assert len(paths) == len(set(paths)), "leakage: an image appears in two splits"
    return fit, cal, test


def read_xyz(path: str) -> np.ndarray:
    import tifffile

    return tifffile.imread(path).astype(np.float32)


def roi_from_fit(fit: list[AdamSample], margin: float = 0.08, max_images: int = 24) -> tuple[int, int, int, int]:
    """Square crop (x0, y0, x1, y1) around the part, from *fit* images only.

    Per image: 2nd-98th percentile of the valid-depth pixel coordinates
    (robust to the sparse outlier points of the structured-light sensor);
    the category ROI is the median box, enlarged by ``margin`` and squared.
    """
    boxes = []
    for s in fit[:max_images]:
        z = read_xyz(s.xyz)[..., 2]
        ys, xs = np.nonzero(z > 0)
        boxes.append([np.percentile(xs, 2), np.percentile(ys, 2), np.percentile(xs, 98), np.percentile(ys, 98)])
    x0, y0, x1, y1 = np.median(np.array(boxes), axis=0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) * (1 + margin) / 2
    h, w = read_xyz(fit[0].xyz).shape[:2]
    half = min(half, cx, cy, w - cx, h - cy)
    return int(cx - half), int(cy - half), int(cx + half), int(cy + half)


def center_roi(path: str, side_fraction: float = 0.55) -> tuple[int, int, int, int]:
    """Square centre crop for the RGB camera (the rig centres the part)."""
    w, h = Image.open(path).size
    side = int(min(w, h) * side_fraction)
    x0, y0 = (w - side) // 2, (h - side) // 2
    return x0, y0, x0 + side, y0 + side


def load_rgb(s: AdamSample, roi: tuple[int, int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    x0, y0, x1, y1 = roi
    rgb = np.array(Image.open(s.rgb).convert("RGB"))[y0:y1, x0:x1]
    if s.mask:
        mask = np.array(Image.open(s.mask).convert("L"))[y0:y1, x0:x1] > 127
    else:
        mask = np.zeros(rgb.shape[:2], dtype=bool)
    return rgb, mask


def load_depth(s: AdamSample, roi: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = roi
    return read_xyz(s.xyz)[y0:y1, x0:x1]


def load_triplet(s: AdamSample, roi: tuple[int, int, int, int]):
    """Cropped (rgb uint8 HxWx3, xyz float HxWx3, mask bool HxW)."""
    x0, y0, x1, y1 = roi
    rgb = np.array(Image.open(s.rgb).convert("RGB"))[y0:y1, x0:x1]
    xyz = read_xyz(s.xyz)[y0:y1, x0:x1]
    if s.mask:
        mask = np.array(Image.open(s.mask).convert("L"))[y0:y1, x0:x1] > 127
    else:
        mask = np.zeros(rgb.shape[:2], dtype=bool)
    return rgb, xyz, mask


def to_tensor(img: np.ndarray, size: int) -> torch.Tensor:
    """uint8 / [0,1] float HxWx3 -> ImageNet-normalised [3,size,size]."""
    from torchvision.transforms import functional as TF

    pil = Image.fromarray(img if img.dtype == np.uint8 else (np.clip(img, 0, 1) * 255).astype(np.uint8))
    pil = pil.resize((size, size), Image.BILINEAR)
    return TF.normalize(TF.to_tensor(pil), (0.485, 0.456, 0.406), (0.229, 0.224, 0.225))


def resize_mask(mask: np.ndarray, size: int) -> np.ndarray:
    return np.array(Image.fromarray(mask.astype(np.uint8) * 255).resize((size, size), Image.NEAREST)) > 127
