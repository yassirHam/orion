# ORION Month 2 — Time series: remaining useful life (RUL) on NASA C-MAPSS

Repartition item: "séries temporelles" (Yassir, Month 2) and the rotation
deliverable "encodeur de séries temporelles". Code: `orion/timeseries/`,
`scripts/run_rul.py`, `scripts/tune_rul.py`, `scripts/report_rul.py`.
Full generated tables: [results_rul.md](results_rul.md).

## Data

NASA C-MAPSS (Saxena et al., PHM 2008; public domain), all four subsets:
FD001/FD003 one operating condition, FD002/FD004 six; FD003/FD004 two fault
modes. Files fetched by `scripts/download_cmapss.py` from two pinned mirrors
and **accepted only if their SHA-256 matches** the digests recorded in the
script (the NASA portal timed out; RUL_FD001 verified identical on both
mirrors, all sizes match the original archive).

## Pipeline (all statistics fitted on training engines only)

* **Operating regimes**: k-means (k = 6 for FD002/FD004) on the 3 settings,
  sensors z-scored per regime. Without it, the flight regime moves the
  sensors more than wear does.
* **Sensor selection by distinct values**, not by std/mean: s8 (≈2388,
  std 0.07, informative) has a *smaller* relative std than s6 (two values,
  uninformative). Counting ≥ 3 distinct values per regime keeps the standard
  14 sensors on FD001 (16 on FD003/FD004, where s6/s10 vary).
* Target: piecewise-linear RUL capped at 125; windows of 30 cycles; short
  test trajectories left-padded; **engine-level** 80/20 train/validation split
  (no engine on both sides, asserted); official test protocol = last window
  of each test engine vs `RUL_FDxxx.txt`.

## Models (each exposes `encode(x) -> [B, 64]` for later multimodal fusion)

| model | design | params (FD001) |
|---|---|---:|
| ridge | flattened window, closed form (sanity baseline) | — |
| LSTM | 2 layers, 64 hidden, last state | 53.8 k |
| TCN | residual dilated **causal** convolutions (1, 2, 4, 8), receptive field 61 ≥ window (unit-tested: the last input cannot affect earlier outputs) | 100.4 k |
| Transformer | pre-LN encoder, 2 layers, d = 64, learned positions, last-token pooling | 103.0 k |

## Two training bugs found and fixed before the final numbers

1. **Raw-cycle targets.** Regressing 0-125 from a zero-initialised head made
   convergence depend on the learning rate (LSTM at lr 3e-4: validation RMSE
   28.9 after 80 epochs). Targets are now RUL/125, rescaled at inference:
   the same LSTM reaches 13.0.
2. **One recipe for all models.** The first run used one schedule for every
   architecture; the TCN early-stopped at ~16 epochs. Hyper-parameters are
   now selected **per model on validation engines only** (`tune_rul.py`,
   FD001, seed 0; 14 grid points: plateau vs warm-up + cosine, lr 1e-3 vs
   3e-4, mean vs last pooling for the Transformer). Test files are never
   read during tuning. Selected: LSTM plateau 3e-4 (val 13.04), TCN cosine
   3e-4 (12.23), Transformer plateau 1e-3 + last pooling (15.21).

## Results (test RMSE in cycles, mean ± std over 3 seeds; seed = validation engines + init)

| subset | ridge | LSTM | **TCN** | Transformer | DCNN, Li et al. 2018 (published) |
|---|---:|---:|---:|---:|---:|
| FD001 | 15.1 ± 0.2 | 14.4 ± 0.6 | **13.9 ± 0.2** | 15.6 ± 0.2 | 12.61 |
| FD002 | 16.5 ± 0.2 | 14.5 ± 0.5 | **13.6 ± 0.4** | 16.0 ± 0.7 | 22.36 |
| FD003 | 16.3 ± 0.3 | **14.0 ± 0.3** | 14.8 ± 0.8 | 16.7 ± 0.6 | 12.64 |
| FD004 | 19.2 ± 0.1 | 14.8 ± 0.4 | **14.7 ± 0.1** | 17.5 ± 0.7 | 23.31 |
| **mean** | 16.8 | 14.4 | **14.3** | 16.4 | |

PHM08 score (asymmetric, late predictions cost more), mean over subsets:
ridge 1010, LSTM 741, TCN 740, Transformer 1180.

Error by remaining life (TCN, seed 0): RMSE **5.7-9.7 cycles for engines
with true RUL ≤ 50** (the decision zone for maintenance), 16-18 cycles above
50, where the 125 cap makes the target itself uncertain. 10-20 % of test
engines are predicted more than 15 cycles late.

## Reading the results

* **Sequence models beat the linear baseline** by 0.7 (FD001) to 4.5
  (FD004) cycles; the gap grows with complexity (multiple regimes and fault
  modes), as expected.
* **TCN ≈ LSTM** (14.3 vs 14.4 mean; TCN better on 3 subsets, LSTM on FD003,
  within ~1 std on FD001/FD004). The TCN costs ~3x the CPU time here because
  its selected schedule runs a fixed 50 epochs.
* **The Transformer is the weakest deep model** on every subset despite its
  own tuning (overfits in ~20 epochs; best validation 15.2 vs 12.2). With
  ~15-45 k short windows, attention has no advantage over local convolutions;
  this matches the RQ-style question "Transformer vs LSTM" with a negative
  answer for this data size.
* **Against the literature:** on FD001/FD003 we are ~1.3-2.2 cycles behind
  the published DCNN; on FD002/FD004 we are ~8-9 cycles *better*, which comes
  from per-regime normalisation (the DCNN paper normalised globally), not from
  the network. Published numbers are context only, they were not rerun here.

## Reproduce

```bash
python -m scripts.download_cmapss
python -m scripts.tune_rul --config configs/m2_rul_cmapss.yaml      # optional: re-select hyper-parameters
for s in FD001 FD002 FD003 FD004; do python -m scripts.run_rul --config configs/m2_rul_cmapss.yaml --subsets $s; done
python -m scripts.report_rul runs/<4 run folders> --out docs/results_rul.md
```

CPU cost: ~5 h for the four subsets in parallel (2 threads each, Ryzen 7 5800H).
