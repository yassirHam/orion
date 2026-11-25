"""ORION Month-2 experiment: RGB + depth fusion on 3D-ADAM (RQ1, O4.4).

Per category and seed (seed = instance split + coreset):

    rgb        PatchCore (WRN50) on the RGB centre crop      -> image score + pixel map
    depth      PatchCore (WRN50) on the depth-normal image    -> image score
    late_mean  mean of calibration-standardised image scores (z_rgb + z_depth) / 2
    late_max   max of the standardised scores

Pixel metrics exist for the RGB branch only (masks are in the RGB frame and
the depth map is not registered to it - see orion/fusion/adam3d.py).
A paired bootstrap over test images gives the 95 % CI of
image-AUROC(fusion) - image-AUROC(best single modality) per category.

Usage:
    python -m scripts.run_fusion --config configs/m2_fusion_adam3d.yaml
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
from orion.fusion.adam3d import (  # noqa: E402
    center_roi, load_adam, load_depth, load_rgb, resize_mask, roi_from_fit, to_tensor,
)
from orion.fusion.geometry import normal_image  # noqa: E402
from orion.fusion.stats import paired_bootstrap  # noqa: E402
from orion.fusion.strategies import Calib, late_fusion  # noqa: E402
from orion.reproducibility import set_seed  # noqa: E402
from orion.vision.backbones import build_extractor  # noqa: E402
from orion.vision.metrics import aupro, image_auroc, pixel_auroc  # noqa: E402
from orion.vision.patchcore import PatchCore, PatchCoreConfig, anomaly_maps  # noqa: E402

METHODS = ["rgb", "depth", "late_mean", "late_max"]


@torch.no_grad()
def features(extractor, tensors: list[torch.Tensor], bs: int = 8) -> torch.Tensor:
    return torch.cat([extractor(torch.stack(tensors[i:i + bs])) for i in range(0, len(tensors), bs)])


def prepare(samples, rgb_roi, depth_roi, size: int, slope_gain: float):
    rgb_t, depth_t, masks = [], [], []
    for s in samples:
        rgb, mask = load_rgb(s, rgb_roi)
        rgb_t.append(to_tensor(rgb, size))
        masks.append(resize_mask(mask, size))
        normals, _ = normal_image(load_depth(s, depth_roi), size, slope_gain=slope_gain)
        depth_t.append(to_tensor(normals, size))
    return rgb_t, depth_t, np.stack(masks)


def score(pc_cfg, seed, f_fit, f_cal, f_test, size, sigma):
    pc = PatchCore(pc_cfg, seed=seed).fit(f_fit)
    s_cal, p_cal = pc.predict(f_cal)
    s_test, p_test = pc.predict(f_test)
    m_cal = anomaly_maps(p_cal, size, sigma).numpy()
    m_test = anomaly_maps(p_test, size, sigma).numpy()
    return s_cal.numpy(), m_cal, s_test.numpy(), m_test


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
    extractor = build_extractor(cfg["backbone"])
    pc_cfg = PatchCoreConfig(**cfg["patchcore"])
    size, sigma = cfg["dataset"]["size"], cfg.get("blur_sigma", 4.0)
    results: dict[str, list[dict]] = {}
    t_all = time.perf_counter()
    for cat in cfg["dataset"]["categories"]:
        runs = []
        for seed in cfg["seeds"]:
            set_seed(seed)
            fit, cal, test = load_adam(cfg["dataset"]["root"], cat, cfg["dataset"]["protocol"], seed=seed)
            depth_roi = roi_from_fit(fit)
            rgb_roi = center_roi(fit[0].rgb, cfg["dataset"]["rgb_center_fraction"])
            t0 = time.perf_counter()
            gain = cfg["geometry"]["slope_gain"]
            r_fit, d_fit, _ = prepare(fit, rgb_roi, depth_roi, size, gain)
            r_cal, d_cal, _ = prepare(cal, rgb_roi, depth_roi, size, gain)
            r_test, d_test, masks = prepare(test, rgb_roi, depth_roi, size, gain)
            y = np.array([s.label for s in test])
            rgb = score(pc_cfg, seed, features(extractor, r_fit), features(extractor, r_cal),
                        features(extractor, r_test), size, sigma)
            dep = score(pc_cfg, seed, features(extractor, d_fit), features(extractor, d_cal),
                        features(extractor, d_test), size, sigma)
            cal_r = Calib.from_normal(rgb[0], rgb[1])
            cal_d = Calib.from_normal(dep[0], dep[1])
            img = {"rgb": rgb[2], "depth": dep[2]}
            for mode in ("late_mean", "late_max"):
                img[mode], _ = late_fusion(rgb[2], rgb[3], cal_r, dep[2], dep[3], cal_d, mode)
            rec = {"category": cat, "seed": seed,
                   "split": {"fit": len(fit), "calibration": len(cal), "test_good": int((y == 0).sum()),
                             "test_defective": int(y.sum())},
                   "rgb_roi": rgb_roi, "depth_roi": depth_roi,
                   "seconds": round(time.perf_counter() - t0, 1)}
            for m in METHODS:
                rec[m] = {"image_auroc": image_auroc(y, img[m])}
            rec["rgb"]["pixel_auroc"] = pixel_auroc(masks, rgb[3])
            rec["rgb"]["aupro"] = aupro(masks, rgb[3])
            best = max(("rgb", "depth"), key=lambda k: rec[k]["image_auroc"])
            for mode in ("late_mean", "late_max"):
                rec[mode]["vs_best_single"] = paired_bootstrap(
                    lambda idx, a=img[mode], b=img[best], y=y: (
                        None if len(set(y[idx])) < 2 else image_auroc(y[idx], a[idx]) - image_auroc(y[idx], b[idx])),
                    len(y), n_boot=cfg["bootstrap"], seed=seed)
                rec[mode]["vs_best_single"]["best_single"] = best
            print(f"[{cat}] seed={seed} imgAUROC rgb={rec['rgb']['image_auroc']:.3f} depth={rec['depth']['image_auroc']:.3f} "
                  f"late_mean={rec['late_mean']['image_auroc']:.3f} late_max={rec['late_max']['image_auroc']:.3f} "
                  f"(rgb pixAUROC={rec['rgb']['pixel_auroc']:.3f}) {rec['seconds']}s", flush=True)
            write_json(run_dir / cat / f"seed_{seed}" / "metrics.json", rec)
            runs.append(rec)
        results[cat] = runs
        manifest["categories"][cat] = {"split_seed0": runs[0]["split"]}
    keys = [f"{m}.image_auroc" for m in METHODS] + ["rgb.pixel_auroc", "rgb.aupro"]
    summary = aggregate(results, keys)
    write_json(run_dir / "summary.json", summary)
    manifest["total_seconds"] = round(time.perf_counter() - t_all, 1)
    write_json(run_dir / "manifest.json", manifest)
    lines = [f"# {cfg['experiment']}\n", "Image AUROC, mean +- std over seeds (%).\n",
             markdown_table(summary, keys, ["RGB", "depth", "late mean", "late max", "RGB pix AUROC", "RGB AUPRO"]),
             "\n## Paired bootstrap (seed 0): image AUROC(fusion) - best single modality\n",
             "| category | fusion | best single | diff | 95 % CI | P(diff<=0) |", "|---|---|---|---:|---|---:|"]
    for cat, runs in results.items():
        for mode in ("late_mean", "late_max"):
            b = runs[0][mode]["vs_best_single"]
            lines.append(f"| {cat} | {mode} | {b['best_single']} | {100 * b['diff']:+.1f} | "
                         f"[{100 * b['ci95'][0]:+.1f}, {100 * b['ci95'][1]:+.1f}] | {b['p_le_0']:.3f} |")
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
