"""Pre-fetch the pretrained weights used by ORION Month 2, pinned by commit.

Pinning matters for reproducibility: ``main`` of a model repo can change, a
commit SHA cannot. ``openai/clip-vit-base-patch16`` only ships a pickle
(``pytorch_model.bin``) on ``main``; the pinned revision is the Hub's
safetensors conversion of the same weights (no arbitrary-code pickle load).

Usage:  python -m scripts.fetch_models [--only clip smolvlm]
"""
from __future__ import annotations

import argparse
import time

MODELS = {
    "clip": ("openai/clip-vit-base-patch16", "5ef227a78de3f75873f373246dac80def63b0003",
             ["*.json", "*.txt", "model.safetensors"]),
    "smolvlm": ("HuggingFaceTB/SmolVLM-256M-Instruct", "7e3e67edbbed1bf9888184d9df282b700a323964",
                ["*.json", "*.txt", "model.safetensors"]),
    "dinov2_s": ("facebook/dinov2-small", None, ["*.json", "model.safetensors"]),
}

REVISIONS = {k: v[1] for k, v in MODELS.items()}


def fetch(name: str) -> str:
    from huggingface_hub import snapshot_download

    repo, rev, patterns = MODELS[name]
    t0 = time.perf_counter()
    path = snapshot_download(repo, revision=rev, allow_patterns=patterns)
    print(f"[models] {name:9s} {repo}@{(rev or 'main')[:10]} -> {path} ({time.perf_counter() - t0:.0f}s)", flush=True)
    return path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(MODELS))
    args = ap.parse_args()
    for name in args.only:
        fetch(name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
