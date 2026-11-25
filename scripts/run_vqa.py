"""ORION Month-2 experiment: generative VLM as inspector + grounded reports (O3.4).

1. On a stratified subset of each category's test set (``per_class`` good +
   ``per_class`` defective, fixed seed), score P(defect) with the VLM's
   yes/no next-token logits and compare its AUROC with PatchCore (Month 1,
   read from the recorded ``scores_seed0.npz`` of a run) on the *same* images.
2. Produce grounded inspection reports (detector verdict + regions + VLM
   description of the detector's top region) for a few defective images.

Usage:
    python -m scripts.run_vqa --config configs/m2_vqa.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.experiment import base_manifest, create_run_dir, load_config, mean_std, write_json  # noqa: E402
from orion.vision.metrics import boxes_from_map, calibrate_threshold, image_auroc  # noqa: E402
from orion.vlm.clip_anomaly import OBJECT_NAMES  # noqa: E402
from orion.vlm.vqa import VLMInspector, defect_question, inspection_report, stratified_subset  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--categories", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.categories:
        cfg["categories"] = args.categories
    run_dir = create_run_dir(cfg)
    manifest = base_manifest(cfg)
    vlm = VLMInspector(cfg["model"]["id"], cfg["model"]["revision"])
    m1 = Path(cfg["patchcore_run"])
    per_cat, reports = {}, []
    t_all = time.perf_counter()
    for cat in cfg["categories"]:
        npz = np.load(m1 / cat / "scores_seed0.npz", allow_pickle=False)
        y, pc_scores, paths = npz["test_labels"], npz["test_scores"], npz["test_paths"]
        idx = stratified_subset(y, cfg["per_class"], seed=cfg["seed"])
        name = OBJECT_NAMES.get(cat, cat)
        t0 = time.perf_counter()
        p_vlm = np.array([vlm.p_yes(Image.open(str(paths[i])).convert("RGB"), defect_question(name)) for i in idx])
        dt = (time.perf_counter() - t0) / len(idx)
        res = {
            "n": int(len(idx)), "n_defective": int(y[idx].sum()),
            "vlm_auroc": image_auroc(y[idx], p_vlm),
            "patchcore_auroc_same_subset": image_auroc(y[idx], pc_scores[idx]),
            "vlm_accuracy_at_0.5": float(((p_vlm >= 0.5).astype(int) == y[idx]).mean()),
            "vlm_mean_p_defect": {"good": float(p_vlm[y[idx] == 0].mean()), "defective": float(p_vlm[y[idx] == 1].mean())},
            "seconds_per_image": round(dt, 2),
        }
        per_cat[cat] = res
        print(f"[{cat}] VLM AUROC={res['vlm_auroc']:.3f} PatchCore={res['patchcore_auroc_same_subset']:.3f} "
              f"acc@0.5={res['vlm_accuracy_at_0.5']:.2f} ({dt:.1f}s/img)", flush=True)
        with open(run_dir / f"{cat}_vqa_scores.json", "w", encoding="utf-8") as f:
            json.dump([{"path": str(paths[i]), "y": int(y[i]), "p_vlm": float(p), "patchcore": float(pc_scores[i])}
                       for i, p in zip(idx, p_vlm, strict=True)], f, indent=1)

        # grounded reports on the highest-scoring defective images
        img_thr = calibrate_threshold(npz["val_scores"], cfg["image_quantile"])
        pix_thr = calibrate_threshold(npz["val_maps"].astype(np.float32), cfg["pixel_quantile"])
        maps = npz["test_maps"].astype(np.float32)
        for i in [j for j in np.argsort(-pc_scores) if y[j] == 1][: cfg["reports_per_category"]]:
            boxes = boxes_from_map(maps[i], pix_thr)
            reports.append(inspection_report(name, str(paths[i]), float(pc_scores[i]), img_thr, boxes,
                                             maps.shape[-1], vlm))
    summary = {
        "per_category": per_cat,
        "mean": {k: mean_std(v[k] for v in per_cat.values())
                 for k in ("vlm_auroc", "patchcore_auroc_same_subset", "vlm_accuracy_at_0.5")},
    }
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "inspection_reports.json", reports)
    manifest["total_seconds"] = round(time.perf_counter() - t_all, 1)
    write_json(run_dir / "manifest.json", manifest)
    lines = [f"# {cfg['experiment']} ({cfg['model']['id']})\n",
             f"Stratified subset: {cfg['per_class']} good + {cfg['per_class']} defective per category, seed {cfg['seed']}.\n",
             "| category | VLM AUROC | PatchCore AUROC (same images) | VLM acc@0.5 | P(defect) good / defective |",
             "|---|---:|---:|---:|---:|"]
    for cat, r in per_cat.items():
        lines.append(f"| {cat} | {r['vlm_auroc']:.3f} | {r['patchcore_auroc_same_subset']:.3f} | "
                     f"{r['vlm_accuracy_at_0.5']:.2f} | {r['vlm_mean_p_defect']['good']:.2f} / "
                     f"{r['vlm_mean_p_defect']['defective']:.2f} |")
    m = summary["mean"]
    lines.append(f"| **mean** | {m['vlm_auroc']['mean']:.3f} | {m['patchcore_auroc_same_subset']['mean']:.3f} | "
                 f"{m['vlm_accuracy_at_0.5']['mean']:.2f} | |")
    (run_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
