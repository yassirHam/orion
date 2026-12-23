# ORION Month 4 — Jalal's Cross-Axis Rotations (Vision Encoder & RL Digital Twin)

Owner: **Jalal Grini** (cross-axis rotations per `ORION_Repartition.pdf`, Page 2:
*"Rotation : entraîne un encodeur vision et une politique RL simple."*).
Code: `orion/rotations/vision_encoder.py`, `orion/rotations/rl_maintenance.py`,
`scripts/run_rotations_jalal.py`, `configs/m4_rotations_jalal.yaml`.

Run `20261223-050643_m4_rotations_jalal_3c316d8d26c8` (3 seeds, mean ± std).

## Rotation 1 — Supervised-Contrastive Industrial Vision Encoder

Trains a compact 3-stage residual CNN (`IndustrialVisionEncoder`, 64-d
L2-normalized embeddings via `encode(x) -> [B, 64]`) with joint cross-entropy +
supervised contrastive loss (`supcon_loss`, temperature 0.2) on ORION's
synthetic MVTec-layout dataset (`orion.synth_data`), using strictly disjoint
train / validation / test splits (`assert_no_leakage`) and selecting the binary
operating threshold on validation data only.

| model | Val AUROC | Test AUROC | Test F1 | Normal-Proto AUROC |
|---|---:|---:|---:|---:|
| `vision_encoder` | 100.0 ± 0.0 | **99.9 ± 0.2** | 91.1 ± 8.7 | **100.0 ± 0.0** |

* **Normal-prototype AUROC (100.0%)** checks one-class embedding separability:
  cosine distance to the mean embedding of normal training images cleanly
  separates held-out defects without using the linear classifier head.
* **Caveat**: as documented in Sprint 1, synthetic gradients with bright/dark
  blobs verify the training & embedding pipeline only and cannot establish
  real-world MVTec performance.

## Rotation 2 — Predictive Maintenance RL Policy (Digital Twin Simulation)

Per the project specification (*"L'agent de RL est entraîné uniquement en
simulation (jumeau numérique)"*), `TurbineDigitalTwinEnv` simulates a 120-cycle
stochastic degradation MDP calibrated to C-MAPSS-like accelerating wear with
noisy health observations:

* **State (4-D)**: `[noisy_health, normalized_cycle, wear_rate, inspection_confidence]`
* **Actions**: `0 = continue` (+2 reward), `1 = inspect` (+2 − 1.2 cost, lowers
  observation noise by 4x), `2 = preventive_maintain` (−18 planned cost, resets
  health). Unplanned breakdown (`health <= 0`) incurs a **−80 failure penalty**.

Evaluated on 50 held-out simulation episodes per seed (3 seeds):

| policy | Mean Reward | Failures / ep | Maintenances / ep |
|---|---:|---:|---:|
| `reactive` (run-to-failure baseline) | 80 ± 0 | 2.00 ± 0.00 | 0.00 ± 0.00 |
| `threshold` (preventive heuristic, h ≤ 0.22) | **200 ± 0** | **0.00 ± 0.00** | 2.00 ± 0.00 |
| `tabular_q` (discretized Q-learning, 250 ep) | 175 ± 22 | **0.007 ± 0.012** | 2.63 ± 0.55 |
| **`dqn` (Double-DQN + reward scaling, 180 ep)** | **199 ± 1.2** | **0.013 ± 0.023** | **1.99 ± 0.023** |

### Findings & Training Progression (Two Bugs Fixed)

1. **Huber / SmoothL1 clipping bug**: with `F.smooth_l1_loss`, TD errors > 1.0
   are clipped to linear slope 1, making the −80 failure penalty look identical
   in gradient magnitude to a −2 step reward; DQN collapsed to `reactive`
   (reward 80, 2.0 failures/ep). Switching to `F.mse_loss` lifted DQN to
   124 ± 50 (1.20 failures/ep).
2. **Double-DQN + reward scaling (`/ 20.0`)**: combining Double-DQN target
   decoupling with reward scaling stabilized Q-targets across all 3 seeds,
   lifting DQN to **199 ± 1.2 reward** and **0.013 failures/ep** — matching the
   domain-tuned `threshold` oracle (**200**) while eliminating **99.3%** of
   unplanned breakdowns without hand-crafting a health threshold.

![Rotations summary](jalal_rotations.png)

## Reproduce

```bash
python -m scripts.run_rotations_jalal --config configs/m4_rotations_jalal.yaml
python -m scripts.evaluate_run runs/<m4_rotations_jalal_run>
```
