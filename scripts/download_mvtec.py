"""Download real MVTec AD categories (O2.1).

MVTec AD is distributed under CC BY-NC-SA 4.0 (research / non-commercial use
with attribution). The original mydrive.ch links used by most repositories now
return 404, so this script pulls the *unmodified* per-category folders from a
public Hugging Face mirror that keeps the original layout and license file:

    https://huggingface.co/datasets/foersben/mvtec-ad

Layout written (identical to the official archive):

    <data-root>/mvtec_ad/<category>/train/good/*.png
    <data-root>/mvtec_ad/<category>/test/<good|defect>/*.png
    <data-root>/mvtec_ad/<category>/ground_truth/<defect>/*_mask.png

The data is never committed (``orion/data/`` is git-ignored). Each run records
the dataset content hash in ``manifest.json`` so results stay traceable.

Usage:
    python -m scripts.download_mvtec --categories bottle hazelnut screw
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

MIRROR_REPO = "foersben/mvtec-ad"
# Pin the mirror to an exact revision so the bytes we evaluate on never change
# underneath us. Override with --revision if the mirror is re-published.
DEFAULT_REVISION = "c75b39616f84db43677bcc8228caaafaf5096d7f"

ALL_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood",
    "zipper",
]


def download(categories: list[str], data_root: str, revision: str) -> Path:
    try:
        from huggingface_hub import snapshot_download
    except ImportError:  # pragma: no cover - dependency guard
        sys.exit("huggingface_hub is required: pip install huggingface_hub")

    unknown = sorted(set(categories) - set(ALL_CATEGORIES))
    if unknown:
        sys.exit(f"unknown categories: {unknown}; valid: {ALL_CATEGORIES}")

    target = Path(data_root) / "mvtec_ad"
    target.mkdir(parents=True, exist_ok=True)
    patterns = [f"{c}/**" for c in categories] + ["license.txt", "readme.txt"]
    print(f"[mvtec] downloading {categories} from {MIRROR_REPO}@{revision} -> {target}")
    snapshot_download(
        repo_id=MIRROR_REPO,
        repo_type="dataset",
        revision=revision,
        allow_patterns=patterns,
        local_dir=str(target),
        max_workers=8,
    )
    for c in categories:
        n_train = len(list((target / c / "train" / "good").glob("*.png")))
        n_test = len(list((target / c / "test").rglob("*.png")))
        n_mask = len(list((target / c / "ground_truth").rglob("*.png")))
        print(f"[mvtec] {c:12s} train={n_train:4d} test={n_test:4d} masks={n_mask:4d}")
        if n_train == 0 or n_test == 0:
            sys.exit(f"[mvtec] ERROR: category {c} looks incomplete")
    return target


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-root", default="data")
    ap.add_argument("--categories", nargs="+", default=["bottle", "hazelnut", "screw"])
    ap.add_argument("--revision", default=DEFAULT_REVISION)
    args = ap.parse_args()
    download(args.categories, args.data_root, args.revision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
