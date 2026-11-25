"""ORION Month-1 experiment runner: one-class detection + localisation (O2.5).

For each category: extract frozen patch features once (fit / val / test),
then for each seed build a PatchCore memory bank, score val + test, compute

    image AUROC, image F1-max, pixel AUROC, AUPRO@30%,
    operating point at a threshold calibrated on *normal validation only*,
    region-level detection (defect regions hit / false regions per good image),

and write everything to a self-contained run folder. Seed 0 additionally
stores anomaly maps (``scores_seed0.npz``) for later fusion with CLIP, and
qualitative panels of the worst false negatives / false positives.

Usage:
    python -m scripts.run_anomaly --config configs/m1_patchcore_wrn50.yaml
    python -m scripts.run_anomaly --config configs/m1_patchcore_dinov2.yaml --categories bottle
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.experiment import (  # noqa: E402
    aggregate, base_manifest, create_run_dir, load_config, markdown_table, write_json,
)
from orion.reproducibility import set_seed  # noqa: E402
from orion.vision.backbones import build_extractor  # noqa: E402
from orion.vision.metrics import (  # noqa: E402
    aupro, boxes_from_map, calibrate_threshold, f1_max, image_auroc, operating_point,
    pixel_auroc, region_detection,
)
from orion.vision.mvtec import (  # noqa: E402
    MVTecDataset, assert_no_leakage, dataset_version, denormalize, load_mvtec,
    split_normal_validation,
)
from orion.vision.patchcore import PatchCore, PatchCoreConfig, anomaly_maps  # noqa: E402
from orion.vision.viz import overlay_panel  # noqa: E402

KEYS = [
    "image_auroc", "image_f1_max", "pixel_auroc", "aupro",
    "operating_point.recall", "operating_point.fpr",
    "region.region_recall", "region.false_regions_per_good_image",
]
LABELS = ["img AUROC", "img F1-max", "pix AUROC", "AUPRO@30%",
          "recall@cal", "FPR@cal", "region recall", "false regions/good"]


@torch.no_grad()
def extract(extractor, samples, ds_cfg, batch_size: int):
    ds = MVTecDataset(samples, ds_cfg["resize"], ds_cfg["crop"], ds_cfg["eval_size"])
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    feats, masks, labels = [], [], []
    for x, m, y, _ in dl:
        feats.append(extractor(x).float())
        masks.append(m.numpy())
        labels.append(np.asarray(y))
    return torch.cat(feats), np.concatenate(masks), np.concatenate(labels)


def evaluate_category(cat: str, cfg: dict, extractor, run_dir: Path) -> tuple[list[dict], dict]:
    ds_cfg = cfg["dataset"]
    root = ds_cfg["root"]
    train_good, test = load_mvtec(root, cat)
    fit_s, val_s = split_normal_validation(train_good, ds_cfg["val_fraction"])
    assert_no_leakage(fit_s, val_s, test)
    bs = cfg.get("batch_size", 16)

    t0 = time.perf_counter()
    f_fit, _, _ = extract(extractor, fit_s, ds_cfg, bs)
    f_val, m_val, y_val = extract(extractor, val_s, ds_cfg, bs)
    f_test, m_test, y_test = extract(extractor, test, ds_cfg, bs)
    t_extract = time.perf_counter() - t0
    n_img = len(fit_s) + len(val_s) + len(test)
    print(f"[{cat}] features fit={tuple(f_fit.shape)} val={len(val_s)} test={len(test)} "
          f"extract={t_extract:.1f}s ({1000 * t_extract / n_img:.0f} ms/img)", flush=True)

    pc_cfg = PatchCoreConfig(**cfg["patchcore"])
    sigma = cfg.get("blur_sigma", 4.0)
    size = ds_cfg["eval_size"]
    cal = cfg["calibration"]
    per_seed = []
    for seed in cfg["seeds"]:
        set_seed(seed)
        model = PatchCore(pc_cfg, seed=seed).fit(f_fit)
        t1 = time.perf_counter()
        s_val, p_val = model.predict(f_val)
        s_test, p_test = model.predict(f_test)
        t_inf = (time.perf_counter() - t1) / (len(val_s) + len(test))
        a_val = anomaly_maps(p_val, size, sigma).numpy()
        a_test = anomaly_maps(p_test, size, sigma).numpy()
        s_val, s_test = s_val.numpy(), s_test.numpy()

        img_thr = calibrate_threshold(s_val, cal["image_quantile"])
        pix_thr = calibrate_threshold(a_val, cal["pixel_quantile"])
        f1 = f1_max(y_test, s_test)
        metrics = {
            "category": cat,
            "seed": seed,
            "image_auroc": image_auroc(y_test, s_test),
            "image_f1_max": f1[0] if f1 else None,
            "pixel_auroc": pixel_auroc(m_test, a_test),
            "aupro": aupro(m_test, a_test),
            "operating_point": operating_point(y_test, s_test, img_thr),
            "region": region_detection(m_test, a_test, y_test, pix_thr, cfg.get("min_region_area", 16)),
            "val_normal_score": {"mean": float(s_val.mean()), "std": float(s_val.std()),
                                 "pixel_mean": float(a_val.mean()), "pixel_std": float(a_val.std())},
            "fit": vars(model.stats),
            "timing": {"extract_seconds": round(t_extract, 2),
                       "inference_ms_per_image": round(1000 * t_inf, 1)},
        }
        out = run_dir / cat / f"seed_{seed}"
        write_json(out / "metrics.json", metrics)
        with open(out / "predictions.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["path", "defect_type", "y_true", "score", "y_pred_calibrated"])
            for s, yt, sc in zip(test, y_test, s_test, strict=True):
                w.writerow([s.path, s.defect_type, int(yt), f"{sc:.6f}", int(sc >= img_thr)])
        print(f"[{cat}] seed={seed} imgAUROC={metrics['image_auroc']:.4f} "
              f"pixAUROC={metrics['pixel_auroc']:.4f} AUPRO={metrics['aupro']:.4f} "
              f"bank={model.stats.bank_size} coreset={model.stats.coreset_seconds}s "
              f"inf={t_inf * 1000:.0f}ms/img", flush=True)
        if seed == cfg["seeds"][0]:
            np.savez_compressed(
                run_dir / cat / "scores_seed0.npz",
                val_scores=s_val, test_scores=s_test, test_labels=y_test,
                test_maps=a_test.astype(np.float16), val_maps=a_val.astype(np.float16),
                test_masks=m_test.astype(np.uint8),
                test_paths=np.array([s.path for s in test]),
                defect_types=np.array([s.defect_type for s in test]),
            )
            _failure_panels(cat, test, y_test, s_test, a_test, m_test, img_thr, pix_thr, cfg, run_dir)
        per_seed.append(metrics)

    info = {
        "fit_images": len(fit_s), "val_images": len(val_s), "test_images": len(test),
        "test_defective": int(y_test.sum()),
        "defect_types": sorted({s.defect_type for s in test if s.label == 1}),
        "dataset_version": dataset_version(root, cat),
    }
    del f_fit, f_val, f_test
    return per_seed, info


def _failure_panels(cat, test, y, s, maps, masks, img_thr, pix_thr, cfg, run_dir):
    n = cfg.get("output", {}).get("n_visual", 6)
    ds_cfg = cfg["dataset"]
    from orion.vision.mvtec import load_image_and_mask

    def img(i):
        x, _ = load_image_and_mask(test[i], ds_cfg["resize"], ds_cfg["crop"], ds_cfg["eval_size"])
        im = denormalize(x)
        if im.shape[0] != ds_cfg["eval_size"]:
            from PIL import Image
            im = np.array(Image.fromarray(im).resize((ds_cfg["eval_size"],) * 2))
        return im

    vmin, vmax = float(np.percentile(maps, 1)), float(np.percentile(maps, 99.9))
    groups = {
        "false_negatives": [i for i in np.argsort(s) if y[i] == 1 and s[i] < img_thr][:n],
        "false_positives": [i for i in np.argsort(-s) if y[i] == 0 and s[i] >= img_thr][:n],
        "true_positives": [i for i in np.argsort(-s) if y[i] == 1][:n],
    }
    for name, idx in groups.items():
        if not idx:
            continue
        overlay_panel(
            [img(i) for i in idx], [maps[i] for i in idx], [masks[i] for i in idx],
            [f"{test[i].defect_type}/{Path(test[i].path).stem} s={s[i]:.2f}" for i in idx],
            str(run_dir / cat / f"{name}.png"), vmin, vmax,
            boxes=[boxes_from_map(maps[i], pix_thr) for i in idx],
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--categories", nargs="*")
    ap.add_argument("--seeds", nargs="*", type=int)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.categories:
        cfg["dataset"]["categories"] = args.categories
    if args.seeds:
        cfg["seeds"] = args.seeds
    torch.set_num_threads(cfg.get("threads", torch.get_num_threads()))

    run_dir = create_run_dir(cfg)
    manifest = base_manifest(cfg)
    print(f"[run] {run_dir}", flush=True)
    t0 = time.perf_counter()
    extractor = build_extractor(cfg["backbone"])
    results: dict[str, list[dict]] = {}
    manifest["categories"] = {}
    for cat in cfg["dataset"]["categories"]:
        per_seed, info = evaluate_category(cat, cfg, extractor, run_dir)
        results[cat] = per_seed
        manifest["categories"][cat] = info
        summary = aggregate(results, KEYS)
        write_json(run_dir / "summary.json", summary)
    manifest["total_seconds"] = round(time.perf_counter() - t0, 1)
    write_json(run_dir / "manifest.json", manifest)
    table = markdown_table(summary, KEYS, LABELS, raw_keys={"region.false_regions_per_good_image"})
    (run_dir / "summary.md").write_text(
        f"# {cfg['experiment']} — backbone `{cfg['backbone']}`\n\n"
        f"Seeds {cfg['seeds']} (mean ± std over seeds, %). Run `{run_dir.name}`.\n\n{table}\n",
        encoding="utf-8",
    )
    print("\n" + table)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
