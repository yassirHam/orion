# ORION — multimodal, explainable industrial AI (research track)

## Orion inspection workspace

From the repo root with the CPU dependencies installed, run

```sh
python -m orion.synth_data
python -m scripts.train
python -m scripts.console
```

Open [the local console](http://127.0.0.1:8080/). The server selects the latest
baseline checkpoint. Use `--run runs/<folder>` to select a trusted run.
The three chapters score a bundled synthetic scratch. The workspace accepts
PNG, JPEG and WebP images for local, in-memory classification. The validation
threshold comes from the run. The orbit graphic illustrates the inspection
process. The classifier makes one decision per image and does not localize defects.
The C-MAPSS comparison uses the published study in docs/results_rul.md.
Use the server on loopback for research only.

Drag the glass sculpture or focus it and use the arrow keys. Scroll through
the three chapters or choose Open workspace. Sound is opt-in. The local
Three.js r180 modules and fonts include their licenses. No frontend build
step or external asset server is required.

| sprint / month | scope (Yassir: Vision / VLM / fusion / time series) | docs |
|---|---|---|
| Sprint 1 | reproducible supervised baseline on a synthetic MVTec-layout set | [docs/dataset.md](docs/dataset.md), [docs/failure_analysis.md](docs/failure_analysis.md) |
| Month 1 | vision pipeline on **real MVTec AD** (7 categories): PatchCore with CNN vs ViT backbones, localisation, calibrated operating point, failure analysis | [docs/month1_vision.md](docs/month1_vision.md) |
| Month 2 | CLIP zero/few-shot + vision-language fusion; generative VLM (VQA) + grounded reports; RGB+depth fusion on 3D-ADAM (RQ1); RUL time-series encoders on NASA C-MAPSS | [docs/month2_vlm.md](docs/month2_vlm.md), [docs/month2_fusion.md](docs/month2_fusion.md), [docs/month2_timeseries.md](docs/month2_timeseries.md) |

## Layout

```
orion/
├── orion/
│   ├── data.py, model.py, evaluate.py, synth_data.py   Sprint-1 baseline (unchanged)
│   ├── reproducibility.py, experiment.py               seeds, git/hardware, run folders, mean±std tables
│   ├── vision/      mvtec loader (masks, normal-only calibration split), backbones (WRN-50, DINOv2),
│   │                PatchCore (greedy coreset, re-weighting), metrics (AUROC, AUPRO, F1-max, regions), viz
│   ├── vlm/         CLIP zero/few-shot + calibrated fusion; SmolVLM yes/no scoring + grounded reports
│   ├── fusion/      3D-ADAM loader (instance-level split), depth->normals, late/early fusion, paired bootstrap
│   └── timeseries/  C-MAPSS pipeline (regime normalisation, unit split), LSTM / TCN / Transformer encoders
├── scripts/         download_* (pinned + verified), run_anomaly, run_clip, run_vqa, run_fusion,
│                    run_rul, tune_rul, report_m1, fetch_models, train (Sprint 1)
├── configs/         one YAML per experiment
├── tests/           36 unit tests (synthetic data only, no downloads)
└── docs/
```

## Setup

```bash
python -m venv --system-site-packages .venv      # reuses an installed CPU torch
.venv/bin/pip install -r requirements.txt
pytest -q tests
```

## Data (never committed; every source pinned to a commit and/or verified by SHA-256)

```bash
python -m scripts.download_mvtec --categories bottle cable hazelnut metal_nut screw carpet leather
python -m scripts.download_3d                     # 3D-ADAM gears
python -m scripts.download_cmapss                 # NASA C-MAPSS FD001-FD004 (sha256-checked)
python -m scripts.fetch_models --only clip smolvlm
```

## Experiments

```bash
python -m scripts.run_anomaly --config configs/m1_patchcore_wrn50.yaml
python -m scripts.run_anomaly --config configs/m1_patchcore_dinov2.yaml
python -m scripts.report_m1 --cnn runs/<wrn50> --vit runs/<dinov2> --out docs/results_month1.md
python -m scripts.run_clip   --config configs/m2_clip.yaml
python -m scripts.run_vqa    --config configs/m2_vqa.yaml
python -m scripts.run_fusion --config configs/m2_fusion_adam3d.yaml
python -m scripts.tune_rul   --config configs/m2_rul_cmapss.yaml   # validation engines only
python -m scripts.run_rul    --config configs/m2_rul_cmapss.yaml
```

Each run writes `runs/<timestamp>_<experiment>_<confighash>/` with the
resolved config, a manifest (git commit, hardware, dataset hashes, timings),
per-category/per-seed metrics, `summary.json` and `summary.md`.

## Headline results (details and caveats in the docs)

| study | result |
|---|---|
| MVTec AD, 7 cat., PatchCore WRN-50 | image AUROC 99.2, pixel AUROC 98.7, AUPRO 93.6 (3 seeds) |
| same, DINOv2 ViT-S/14 | 99.3 / 98.7 / **95.2** (ViT localises better, 3x slower on CPU) |
| CLIP, 0-shot -> 1-shot -> calibrated VL fusion 1-shot | AUPRO 72.3 -> 89.8 -> **91.1** |
| SmolVLM-256M as detector | AUROC 0.67 vs PatchCore 0.99 on the same images -> used only to describe |
| RGB + depth late fusion (3D-ADAM, leak-free split) | 92.5 vs RGB 93.2: no general gain; significant only on rackgear (+5.9, CI > 0) |
| C-MAPSS RUL, 4 subsets, test RMSE (cycles) | TCN 14.3, LSTM 14.4, Transformer 16.4, ridge 16.8 (mean over FD001-FD004, 3 seeds); 5.7-9.7 for engines with RUL <= 50 |

## Month 4 evaluation and Sentinel integration

From the repository root, run `python -m scripts.evaluate_run runs/<run>`
after training or any of the vision, CLIP, VQA, fusion or RUL experiments.
The command saves numeric metrics in `evaluation.json`. Research runs retain
their native units and category means. Consult the corresponding summary
and per-seed files for dispersion and the paired fusion comparisons.
A missing or non-finite mean fails evaluation.

For the supervised baseline, the evaluator uses held-out predictions at
the threshold selected on validation data. It reports AUROC, Brier score
(lower is better), false alarms among good parts, recall and sample count
by defect, and a 95% percentile interval for defect F1 from 2,000 seeded
resamples within each class. This interval conditions on the trained model
and class counts. It excludes training variability. The synthetic run tests
the pipeline only. Its scores cannot establish industrial performance.

[Sentinel's MLflow job](https://github.com/yassirHam/sentinel/tree/main/integration)
runs the CPU baseline end to end and records the evaluation and checkpoint.
