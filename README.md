# ORION — Multimodal, Explainable Industrial AI

## 1. Project Overview
ORION is a reproducible, CPU-verifiable industrial AI research platform covering surface defect inspection, vision-language localization and reporting, multimodal RGB-D fusion, remaining useful life (RUL) prognostics, industrial knowledge graphs, graph neural networks (GNNs), and grounded Graph RAG.

## 2. System Architecture
ORION integrates visual perception, time-series prognostics, and structured graph reasoning:
- **Visual & Multimodal Perception**: PatchCore (WideResNet-50 / DINOv2 ViT-S/14), CLIP calibrated vision-language fusion, SmolVLM-256M grounded crop description, and 3D-ADAM RGB-D late fusion.
- **Prognostics**: Regime-normalized Ridge, LSTM, TCN, and Transformer encoders on NASA C-MAPSS (FD001–FD004).
- **Graph & Retrieval Reasoning**: Dual-backend Industrial Knowledge Graph (Neo4j 5.26 + NetworkX), PyTorch Geometric GNNs (GCN, GraphSAGE, R-GCN, GAT), grounded Graph RAG, and calibrated retrieval fusion.
- **Planning Agents & Digital-Twin RL**: State-graph maintenance planning agent (`orion/agents/`), OpenAI-compatible tool registry, safety-floor multimodal decision fusion, and multi-policy digital-twin RL (`orion/rl/`: PPO, Double-DQN, Tabular Q).
- **Interactive Laboratory**: Zero-build local console (`scripts/console.py`, `console/`) serving live CPU inference, exported PatchCore heatmaps, recorded study dossiers, Graph RAG `/diagnose`, and planning `/plan` endpoints.

## 3. Research Work Packages & Contributions

| Work Package | Scope | Key Docs & Artifacts |
|---|---|---|
| Visual Anomaly Detection | PatchCore CNN vs DINOv2 on 7 MVTec AD categories, normal-only calibration, failure analysis | `docs/results_yassir.md`, `docs/results_month1.md`, `docs/failure_analysis.md` |
| Vision-Language Models | CLIP 0/1/4-shot calibrated VL fusion, SmolVLM-256M logit scoring & grounded reports | `docs/month2_vlm.md`, `docs/yassir_vlm_fusion.png` |
| Multimodal RGB-D Fusion | 3D-ADAM data leakage audit, depth normals, late fusion & paired bootstrap CIs | `docs/month2_fusion.md`, `docs/yassir_rgbd_fusion.png` |
| Predictive Maintenance | NASA C-MAPSS (FD001–FD004) RUL encoders, RMSE, PHM08 score, CPU cost | `docs/results_rul.md`, `docs/yassir_rul_comparison.png` |
| Knowledge Graph & Retrieval | Dual Neo4j/NetworkX industrial ontology (224 nodes, 1,338 edges), BM25/Dense/KG-PPR | `docs/month1_kg_retrieval.md` |
| Graph Neural Networks | Leak-free PyG GNNs (GCN, GraphSAGE, R-GCN, GAT), telemetry-only & 707-engine NASA C-MAPSS benchmarks | `docs/month2_gnn_graphrag.md`, `docs/real_data_benchmark_jalal.md` |
| Graph RAG & Additional Experiments | Grounded Graph RAG, RRF/z-score retrieval fusion, SupCon vision encoder, Double-DQN digital twin | `docs/month3_retrieval_fusion.md`, `docs/month4_rotations_jalal.md`, `docs/results_jalal.md` |
| Planning Agents & Digital-Twin RL | State-graph tool-calling planner (`POST /plan`), KG maintenance lookup, safety-floor decision fusion, 3-seed PPO/Double-DQN benchmark | `docs/agents_rl_planning.md`, `docs/results_agents_rl.json`, `scripts/run_agents_rl.py` |

## 4. Experimental Results Summary

| Study | Headline Result | Notes |
|---|---|---|
| MVTec AD (7 cat.), PatchCore WRN-50 | 99.2% img AUROC / 98.7% pix AUROC / 93.6% AUPRO | 377 ms kNN/img; ~2h 10m full 3-seed CPU run |
| MVTec AD (7 cat.), PatchCore DINOv2 ViT-S/14 | 99.3% img AUROC / 98.7% pix AUROC / **95.2% AUPRO** | +1.62 pp AUPRO (wins 5/7); 335 ms kNN/img; ~6h full CPU run |
| Normal-only threshold calibration | Leather FPR 65.6% (`q99_val`) -> **40.6%** (`mean+3sd_val`) | +3.02 val SD test-good shift on leather, +2.11 SD on carpet |
| CLIP few-shot VL fusion | 0-shot 72.3% -> 1-shot vision 89.8% -> **Calibrated 91.1% AUPRO** | Naive raw average drops to 84.1% due to score scale mismatch |
| SmolVLM-256M vs PatchCore | VLM 0.667 AUROC vs **PatchCore 0.994** (same 140 images) | VLM restricted to crop description; never alters pass/fail verdict |
| 3D-ADAM RGB-D (leak-free split) | Mean 92.5% vs RGB 93.2%; **rackgear 84.0% -> 87.6% (+3.6 pp)** | Seed-0 paired bootstrap: +5.9 pp, 95% CI `[0.1, 12.8]` |
| NASA C-MAPSS RUL (FD001–FD004) | **TCN 14.3** (1702 s), **LSTM 14.4** (619 s), Transf. 16.4, Ridge 16.8 | PHM08: TCN 740, LSTM 741; 5.7–9.7 RMSE when RUL <= 50 |
| Industrial KG + PyG GNN (707 NASA engines) | GraphSAGE/R-GCN/GAT beat MLP; **GCN 93.4–95.2% LP AUROC** | MLP stays at 50.0% chance on cross-entity SOP link prediction |
| Grounded Graph RAG & Retrieval Fusion | **97.8% causal path coverage**, 100% faithfulness; RRF 95.4% nDCG@5 | Naive score averaging drops -1.17 pp nDCG@5 |
| Digital-Twin RL Maintenance (3 seeds) | **Threshold oracle 200.0** (0.000 fail/ep), **Double-DQN 199.0 ± 1.3** (0.000), **PPO 180.0 ± 16.2** (0.333), Tabular Q 177.2 | All learned policies beat reactive (80.0, 2.000 fail/ep); simple threshold baseline leads in simulation |
| Planning Agent & Decision Fusion | 6/6 scenarios routed (`LOW` to `CRITICAL`), safety-floor & entropy escalation (`9.1–113.4 ms` CPU) | Exposes `POST /plan` with full tool-call trace and KG SOP citations |

## 5. Interactive Demonstration (Offline-Ready)

```bash
python -m orion.synth_data
python -m scripts.train
python -m scripts.export_console_evidence
python -m scripts.console
```

Open `http://127.0.0.1:8080/`. The console clearly distinguishes **live local inference** (`/inspect`, `/diagnose`) from **exported PatchCore maps** (`console/evidence/patchcore_outputs.json`) and **recorded study benchmarks**, with JSON report export and zero external asset dependencies.

## 6. Setup & Reproducibility

```bash
python -m venv --system-site-packages .venv
.venv/bin/pip install -r requirements.txt
ruff check --isolated --select E9,F .
pytest -q tests
```

Regenerate consolidated reports and figures from archived summaries:

```bash
python -m scripts.report_yassir
python -m scripts.report_jalal
python -m scripts.run_agents_rl
```

## 7. Limitations
- **3D-ADAM registration**: RGB and depth frames are unregistered in the released dataset, restricting evaluation to image-level late fusion until registered RGB-D data (official MVTec 3D-AD) is obtained.
- **Compact VLM scale**: SmolVLM-256M (256M parameters) cannot act as a standalone detector and can hallucinate on hard defects; larger open-weights VLMs (e.g., Qwen3-VL-2B) require higher download bandwidth.
- **Calibration shift**: Static offline thresholds experience high false positive rates on high-variance textures (`leather`, `carpet`), motivating online drift monitoring in production.
- **End-to-end orchestration**: Vision, RUL, and Graph RAG modules are verified independently and exposed via local HTTP endpoints; full automated factory-floor orchestration remains future integration work.
