"""ORION Month-2 experiment: vision-language anomaly detection with CLIP (O3.2).

Methods (all with one frozen CLIP ViT-B/16, no gradient step, no defect image):

    language_0shot   compositional text prompts only (zero-shot)
    vision_kshot     k normal reference images, patch-token memory
    fused_kshot      WinCLIP+-style fusion of the two (image + pixel level)

k in ``shots`` and ``seeds`` pick *which* normal images are the references,
so mean +- std over seeds measures sensitivity to the reference choice.

Usage:
    python -m scripts.run_clip --config configs/m2_clip.yaml
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.experiment import (  # noqa: E402
    aggregate, base_manifest, create_run_dir, load_config, markdown_table, write_json,
)
from orion.vision.metrics import aupro, f1_max, image_auroc, pixel_auroc  # noqa: E402
from orion.vision.mvtec import dataset_version, load_image_and_mask, load_mvtec  # noqa: E402
from orion.vlm.clip_anomaly import CLIP_MEAN, CLIP_STD, OBJECT_NAMES, ClipAnomaly, upsample  # noqa: E402


def encode_all(clip: ClipAnomaly, samples, size: int, bs: int = 16):
    outs, masks = [], []
    for i in range(0, len(samples), bs):
        batch = [load_image_and_mask(s, size, size, size, CLIP_MEAN, CLIP_STD) for s in samples[i:i + bs]]
        outs.append(clip.encode(torch.stack([b[0] for b in batch])))
        masks += [b[1].numpy() for b in batch]
    return outs, np.stack(masks)


def metrics(y, img, maps, masks) -> dict:
    f1 = f1_max(y, img)
    return {
        "image_auroc": image_auroc(y, img),
        "image_f1_max": f1[0] if f1 else None,
        "pixel_auroc": pixel_auroc(masks, maps),
        "aupro": aupro(masks, maps),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--categories", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.categories:
        cfg["dataset"]["categories"] = args.categories
    run_dir = create_run_dir(cfg)
    manifest = base_manifest(cfg)
    manifest["categories"] = {}
    clip = ClipAnomaly(cfg["model"]["id"], tuple(cfg["model"]["mid_layers"]), revision=cfg["model"]["revision"])
    size, sigma = cfg["dataset"]["size"], cfg.get("blur_sigma", 4.0)
    results: dict[str, list[dict]] = {}
    t_start = time.perf_counter()
    for cat in cfg["dataset"]["categories"]:
        train, test = load_mvtec(cfg["dataset"]["root"], cat)
        t0 = time.perf_counter()
        enc, masks = encode_all(clip, test, size)
        t_enc = (time.perf_counter() - t0) / len(test)
        y = np.array([s.label for s in test])
        name = OBJECT_NAMES.get(cat, cat.replace("_", " "))

        lang_img, lang_map = [], []
        for e in enc:
            i, m = clip.language_scores(e, name)
            lang_img.append(i)
            lang_map.append(m)
        lang_img = torch.cat(lang_img).numpy()
        lang_pix = upsample(torch.cat(lang_map), size, sigma).numpy()
        zero = metrics(y, lang_img, lang_pix, masks)
        print(f"[{cat}] language 0-shot imgAUROC={zero['image_auroc']:.3f} pixAUROC={zero['pixel_auroc']:.3f} "
              f"AUPRO={zero['aupro']:.3f} ({1000 * t_enc:.0f} ms/img)", flush=True)

        runs = []
        for seed in cfg["seeds"]:
            rec = {"category": cat, "seed": seed, "language_0shot": zero}
            for k in cfg["shots"]:
                rng = np.random.RandomState(seed)
                shots = [train[i] for i in rng.choice(len(train), k, replace=False)]
                shot_px = [load_image_and_mask(s, size, size, size, CLIP_MEAN, CLIP_STD)[0][None] for s in shots]
                sup = [clip.encode(px) for px in shot_px]           # one ClipOutputs per shot
                memory = clip.build_memory(sup)
                vis = torch.cat([clip.vision_map(e, memory) for e in enc])
                vis_pix = upsample(vis, size, sigma).numpy()
                vis_img = vis.flatten(1).max(1).values.numpy()
                rec[f"vision_{k}shot"] = metrics(y, vis_img, vis_pix, masks)
                # naive fusion of raw scores (ablation: scale mismatch)
                rec[f"fusednaive_{k}shot"] = metrics(y, (lang_img + vis_img) / 2, (lang_pix + vis_pix) / 2, masks)
                # calibrated fusion: z-score both branches with statistics of the shots only
                st = clip.shot_statistics(sup, name, mirrored=clip.encode(shot_px[0].flip(-1)) if k == 1 else None)
                z = lambda v, key, st=st: (v - st[key][0]) / st[key][1]  # noqa: E731
                fused_img = (z(lang_img, "lang_img") + z(vis_img, "vis_img")) / 2
                fused_pix = (z(lang_pix, "lang_pix") + z(vis_pix, "vis_pix")) / 2
                rec[f"fused_{k}shot"] = metrics(y, fused_img, fused_pix, masks)
                rec[f"fused_{k}shot"]["shot_statistics"] = st
                print(f"[{cat}] seed={seed} k={k} vision imgAUROC={rec[f'vision_{k}shot']['image_auroc']:.3f} "
                      f"fused imgAUROC={rec[f'fused_{k}shot']['image_auroc']:.3f} "
                      f"pixAUROC={rec[f'fused_{k}shot']['pixel_auroc']:.3f}", flush=True)
            write_json(run_dir / cat / f"seed_{seed}" / "metrics.json", rec)
            runs.append(rec)
        results[cat] = runs
        manifest["categories"][cat] = {"test_images": len(test), "test_defective": int(y.sum()),
                                       "dataset_version": dataset_version(cfg["dataset"]["root"], cat),
                                       "encode_ms_per_image": round(1000 * t_enc, 1)}
    methods = ["language_0shot"] + [f"{m}_{k}shot" for k in cfg["shots"] for m in ("vision", "fusednaive", "fused")]
    keys = [f"{m}.{metric}" for m in methods for metric in ("image_auroc", "pixel_auroc", "aupro")]
    summary = aggregate(results, keys)
    write_json(run_dir / "summary.json", summary)
    manifest["total_seconds"] = round(time.perf_counter() - t_start, 1)
    write_json(run_dir / "manifest.json", manifest)
    md = [f"# {cfg['experiment']} - CLIP {cfg['model']['id']}\n",
          f"Seeds {cfg['seeds']} choose the k normal reference images (mean +- std, %).\n"]
    for metric in ("image_auroc", "pixel_auroc", "aupro"):
        md.append(f"\n## {metric}\n")
        md.append(markdown_table(summary, [f"{m}.{metric}" for m in methods], methods))
    (run_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
