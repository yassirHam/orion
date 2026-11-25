"""Download real RGB + 3D industrial anomaly data for the fusion study (O4.1).

Source: **3D-ADAM** (McHard et al., 2025, arXiv:2507.07838), CC BY-NC-SA 4.0 —
additive-manufactured parts (gears, grippers, ...) captured with a MechMind
Nano structured-light sensor. Each sample has an RGB image (``rgb/*.png``), an
organised point map (``xyz/*.tiff``, float32 H x W x 3 in mm) and, for defects,
a pixel mask (``ground_truth/*.png``) — the MVTec 3D-AD layout.

The anomalib release used here (``pmchard/3D-ADAM_anomalib``) has **no
defect-free test images**: normal test samples come from ``validation/good``,
which the fusion pipeline never trains on or tunes on (docs/fusion.md).

Why not MVTec 3D-AD? The official mydrive.ch link is dead (HTTP 404) and the
only Hugging Face mirror found (``pjramg/potato_mvtec3d``) is incomplete
(e.g. 102 train RGB images but only 7 point maps), so it cannot be evaluated
honestly.

The mirror is pinned to an exact commit so the evaluated bytes are fixed.

Usage:
    python -m scripts.download_3d --categories spurgear helicalgear2 rackgear spiralgear
"""
from __future__ import annotations

import argparse
from pathlib import Path

REPO = "pmchard/3D-ADAM_anomalib"
REVISION = "b1081b2953e8075a1985dde729cabd498e67d84b"
SUBDIR = "adam_3d"


def download(categories: list[str], data_root: str) -> Path:
    from huggingface_hub import snapshot_download

    target = Path(data_root) / SUBDIR
    patterns = [f"{c}/*/*/{kind}/*" for c in categories for kind in ("rgb", "xyz", "ground_truth")]
    print(f"[3d] {categories} from {REPO}@{REVISION[:10]} -> {target}")
    snapshot_download(
        repo_id=REPO, repo_type="dataset", revision=REVISION,
        allow_patterns=patterns, local_dir=str(target), max_workers=8,
    )
    for c in categories:
        n_rgb = len(list((target / c).rglob("rgb/*.png")))
        n_xyz = len(list((target / c).rglob("xyz/*.tiff")))
        n_gt = len(list((target / c).rglob("ground_truth/*.png")))
        print(f"[3d] {c:14s} rgb={n_rgb:4d} xyz={n_xyz:4d} masks={n_gt:4d}")
        if n_rgb == 0 or n_rgb != n_xyz:
            raise SystemExit(f"[3d] ERROR: {c} incomplete (rgb={n_rgb}, xyz={n_xyz})")
    return target


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--categories", nargs="+",
                    default=["spurgear", "helicalgear2", "rackgear", "spiralgear"])
    args = ap.parse_args()
    download(args.categories, args.data_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
