"""Generate genuine PatchCore anomaly maps and bundle real recorded study artifacts for the Orion console."""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from orion.vision.backbones import WideResNetPatches
from orion.vision.patchcore import PatchCore, PatchCoreConfig

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "synthetic_widget"
OUT = ROOT / "console" / "evidence"


def load_tensor(path: Path, size: int = 128) -> torch.Tensor:
    tf = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    with Image.open(path) as img:
        return tf(img.convert("RGB"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)

    # Copy real recorded artifacts from docs/ and latest run
    for src, dst_name in [
        (ROOT / "docs" / "rul_predictions.png", "rul_predictions.png"),
        (ROOT / "docs" / "results_rul.json", "results_rul.json"),
        (ROOT / "docs" / "results_month1.json", "results_month1.json"),
    ]:
        if src.exists():
            shutil.copy2(src, OUT / dst_name)

    # Fit genuine PatchCore on 30 normal images; calibrate on 10 held-out normal images
    train_paths = sorted((DATA / "train" / "good").glob("*.png"))[:40]
    fit_paths = train_paths[:30]
    cal_paths = train_paths[30:40] if len(train_paths) > 30 else train_paths[-5:]
    if not fit_paths:
        raise SystemExit(f"No training images found in {DATA / 'train' / 'good'}")

    try:
        extractor = WideResNetPatches(pretrained=True)
        backbone_label = "WideResNet-50-2 (ImageNet pretrained)"
    except Exception:
        extractor = WideResNetPatches(pretrained=False)
        backbone_label = "WideResNet-50-2 (unpretrained fallback)"

    fit_batch = torch.stack([load_tensor(p) for p in fit_paths])
    cal_batch = torch.stack([load_tensor(p) for p in cal_paths])
    with torch.no_grad():
        fit_feats = extractor(fit_batch)
        cal_feats = extractor(cal_batch)

    detector = PatchCore(PatchCoreConfig(coreset_ratio=0.15, projection_dim=128, num_neighbors=9), seed=0)
    detector.fit(fit_feats)

    # Calibrate threshold on held-out normal images (normal-only max)
    cal_scores, _ = detector.predict(cal_feats)
    cal_threshold = float(cal_scores.max().item())

    # Pick representative real test samples across every defect folder
    test_root = DATA / "test"
    samples_spec = []
    for sub in sorted(p for p in test_root.iterdir() if p.is_dir()):
        imgs = sorted(sub.glob("*.png"))
        if not imgs:
            continue
        chosen = imgs[1] if (sub.name == "spot" and len(imgs) > 1) else imgs[0]
        samples_spec.append((sub.name, chosen))

    samples_out = []
    raw_maps = []
    for defect_name, img_path in samples_spec:
        x = load_tensor(img_path).unsqueeze(0)
        t0 = time.perf_counter()
        with torch.no_grad():
            f = extractor(x)
            scores, amaps = detector.predict(f)
        ms = (time.perf_counter() - t0) * 1000.0
        amap = amaps[0]  # [h, w] numpy float32
        raw_maps.append(amap)
        dst_img = f"sample_{defect_name}_{img_path.name}"
        shutil.copy2(img_path, OUT / dst_img)
        samples_out.append({
            "id": defect_name,
            "label": f"{defect_name} ({img_path.name})",
            "image": f"evidence/{dst_img}",
            "source_path": str(img_path.relative_to(ROOT)).replace("\\", "/"),
            "is_defective_gt": defect_name != "good",
            "image_score": round(float(scores[0]), 4),
            "threshold_max_cal": round(cal_threshold, 4),
            "predicted_defective": bool(float(scores[0]) >= cal_threshold),
            "inference_ms": round(ms, 1),
            "raw_min": round(float(amap.min()), 4),
            "raw_max": round(float(amap.max()), 4),
            "grid_h": int(amap.shape[0]),
            "grid_w": int(amap.shape[1]),
            "_amap": amap,
        })

    # Global min/max normalization across the test set so good vs defective contrast is genuine
    g_min = float(min(m.min() for m in raw_maps))
    g_max = float(max(m.max() for m in raw_maps))
    span = max(g_max - g_min, 1e-6)
    norm_thresh = round((cal_threshold - g_min) / span, 3)

    for s in samples_out:
        amap = s.pop("_amap")
        norm = np.clip((amap - g_min) / span, 0.0, 1.0)
        s["norm_map"] = [[round(float(v), 3) for v in row] for row in norm]
        s["norm_peak"] = round(float(norm.max()), 3)
        py, px = np.unravel_index(int(np.argmax(norm)), norm.shape)
        s["peak_rc"] = [int(py), int(px)]

    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backbone": backbone_label,
        "dataset": "synthetic_widget",
        "n_fit_images": len(fit_paths),
        "n_cal_images": len(cal_paths),
        "calibration_rule": "max_cal",
        "bank_size": detector.stats.bank_size,
        "coreset_seconds": detector.stats.coreset_seconds,
        "threshold_max_cal_raw": round(cal_threshold, 4),
        "threshold_max_cal_norm": norm_thresh,
        "global_min": round(g_min, 4),
        "global_max": round(g_max, 4),
        "samples": samples_out,
    }
    (OUT / "patchcore_outputs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Exported {len(samples_out)} genuine PatchCore maps (bank={detector.stats.bank_size}, backbone={backbone_label})")


if __name__ == "__main__":
    main()
