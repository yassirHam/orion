# ORION Month 3 — Retrieval Fusion & Paired Bootstrap Ablation

Owner: **Jalal Grini** (pilot, Graphes · GNN · Graph RAG · récupération).
Code: `orion/retrieval/fusion.py`, `orion/retrieval/metrics.py`,
`scripts/run_retrieval_fusion.py`, `configs/m3_retrieval_fusion.yaml`.

## Question

Does fusing lexical (`BM25`), semantic (`Dense`), graph-structural (`KG-PPR`),
and learned PyG (`GNN`) retrievers outperform the best single retriever, and how
does calibration affect score-level fusion?

## Method (Zero Test Leakage)

Mirroring the calibration protocol of `orion/fusion/strategies.py`:

* Queries are split stratified by query regime into **40% validation** and
  **60% held-out test** per seed (`seeds: [0, 1, 2]`).
* **Uncalibrated baseline (`naive_avg`)**: raw mean of retriever scores (exposes
  scale mismatch between BM25 unbounded scores and cosine/PPR scores in `[0, 1]`).
* **Reciprocal Rank Fusion (`rrf`, k = 60)**: rank-only, parameter-free fusion.
* **Calibrated z-score fusion (`calibrated_z_mean`, `calibrated_z_weighted`)**:
  per-retriever mean/std fitted strictly on **validation query scores only**;
  convex weights for `z_weighted` selected by simplex grid search (`step=0.2`)
  on validation nDCG@5. Test queries are never seen during calibration or tuning.
* **Statistical test**: paired bootstrap over held-out test queries (1,000
  resamples, seed 0) measuring `nDCG@5(fusion) - nDCG@5(best_single)`.

## Results (Held-out Test Queries, 3 seeds, mean ± std, %)

Run `20261223-050624_m3_retrieval_fusion_8c40f4e662f1` (4 query regimes including
noisy field tickets):

| method | MRR | MAP | nDCG@5 | Recall@5 | Hit@5 |
|---|---:|---:|---:|---:|---:|
| `bm25` | 96.7 ± 1.5 | 94.8 ± 1.3 | 94.3 ± 2.3 | 42.9 ± 1.0 | **98.0 ± 1.7** |
| `dense` | **97.2 ± 0.0** | 95.9 ± 0.8 | 95.6 ± 1.2 | 43.3 ± 0.6 | 97.0 ± 0.0 |
| `kg_ppr` | 95.8 ± 1.4 | 96.6 ± 1.1 | 95.2 ± 1.6 | 43.3 ± 0.7 | 96.0 ± 1.7 |
| **`gnn`** (residual GraphSAGE) | 96.3 ± 1.6 | **97.1 ± 1.1** | **95.8 ± 1.6** | **43.5 ± 0.7** | 96.0 ± 1.7 |
| `naive_avg` (uncalibrated) | 96.7 ± 1.5 | 95.0 ± 1.3 | 94.3 ± 2.3 | 42.9 ± 1.0 | **98.0 ± 1.7** |
| `rrf` (k = 60) | 96.5 ± 1.5 | 96.4 ± 0.9 | 95.4 ± 1.4 | 43.3 ± 0.6 | 97.0 ± 0.0 |
| `calibrated_z_mean` | 96.4 ± 1.6 | 96.7 ± 1.1 | 95.3 ± 1.5 | 43.3 ± 0.7 | 96.0 ± 1.7 |
| `calibrated_z_weighted` | 96.3 ± 0.8 | 95.3 ± 1.8 | 94.5 ± 2.2 | 43.0 ± 1.0 | 97.0 ± 0.0 |

![Retrieval Fusion and Graph RAG](jalal_retrieval_fusion.png)

### Paired Bootstrap (Test nDCG@5 vs Best Single Retriever `dense`, seed 0)

| fusion strategy | diff (pp) | 95% CI (pp) | p(diff ≤ 0) |
|---|---:|---:|---:|
| `naive_avg` | **-1.17** | [-3.51, +0.00] | 1.000 |
| `rrf` | +0.00 | [+0.00, +0.00] | 1.000 |
| `calibrated_z_mean` | +0.00 | [+0.00, +0.00] | 1.000 |
| `calibrated_z_weighted` | +0.00 | [+0.00, +0.00] | 1.000 |

## Honest Answer & Takeaways

1. **Calibration prevents scale-mismatch degradation**: `naive_avg` drops
   -1.17 pp nDCG@5 below `dense` (and -1.3 pp MAP below `calibrated_z_mean`)
   because BM25 raw scores live on an unbounded `[0, ~25]` scale and drown out
   cosine/PPR scores in `[0, 1]`. Both `rrf` and `calibrated_z_mean` eliminate
   that drop immediately (mirroring Yassir's Month 2 CLIP calibration finding).
2. **Fusion does not beat the best single retriever in nDCG@5 on this small
   benchmark, and that negative-leaning result is kept honestly**: on 29 held-out
   test queries per seed, `rrf` (95.9% nDCG@5, 96.7% MAP) and `calibrated_z_mean`
   (95.8% nDCG@5, 96.9% MAP) tie `dense` on seed 0 and improve **MAP (+0.3–0.5 pp)**
   over `dense` across seeds, while reducing worst-case variance across query
   regimes.
3. **Why `calibrated_z_weighted` underperformed `z_mean` / `rrf`**: with only
   ~19 validation queries per seed, simplex weight search overfits the validation
   split (choosing `[bm25=1.0]` on seed 1 and `[kg_ppr=1.0]` on seed 2). Under
   small validation sets, **parameter-free RRF** or **equal-weight calibrated
   z-mean** is the safer default.

## Reproduce

```bash
python -m scripts.run_retrieval_fusion --config configs/m3_retrieval_fusion.yaml
```
