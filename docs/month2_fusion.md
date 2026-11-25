# ORION Month 2 — Multimodal fusion: RGB + depth on 3D-ADAM (RQ1)

**Question (RQ1):** does fusing modalities beat the best single modality?
Run `20261030-174842_m2_fusion_rgb_depth_32e7bb262a99`
(`configs/m2_fusion_adam3d.yaml`, `scripts/run_fusion.py`).

## Data and what the audit of the data changed

**3D-ADAM** (McHard et al., 2025, arXiv:2507.07838, CC BY-NC-SA 4.0):
additive-manufactured gears captured with a MechMind Nano structured-light
sensor; categories spurgear, helicalgear2, rackgear, spiralgear; defects
bulge, cut, hole, over/under-extrusion. Mirror pinned to commit `b1081b29…`
(`scripts/download_3d.py`). MVTec 3D-AD was the first choice; its official
link is dead (HTTP 404) and the only mirror found is incomplete (102 RGB
training images, 7 point maps), so it could not be evaluated honestly.

Three problems found by inspecting the data before trusting any number:

1. **Train/test leakage by view.** `validation/good/000_C` is view C of the
   same printed part as `train/good/000_{A,B,D}`. The release's normal test
   images are other views of training parts. Excluding those parts from
   training leaves 0-6 images per category, so all defect-free images are
   pooled and split **by part instance** (60 % fit / 15 % calibration / 25 %
   test, seeded); every view of a part lands on one side
   (`orion/fusion/adam3d.py`, test `test_instance_split_never_shares_a_part_between_splits`).
   The leaky official protocol is kept as `protocol: official` and a test
   proves the leak exists.
2. **"xyz" files are depth, not point maps.** All three TIFF channels are
   identical (normalised depth 0.05-0.53). Surface normals are therefore
   computed from depth gradients with one fixed slope gain for all images
   (`orion/fusion/geometry.py`), not by cross products of X/Y/Z.
3. **RGB and depth are not registered.** Rendered side by side
   (preview in the run notes), the depth map shows the perforated fixture
   plate at another scale and position; the part does not overlap the RGB
   part, and no calibration is shipped. Defect masks are drawn on RGB.
   Consequence: pixel-level and early (feature-level) fusion are **not
   possible on this release**; the study is restricted to image-level late
   fusion, and pixel metrics are reported for RGB only. Each branch uses its
   own crop (RGB centre crop; depth = valid-depth ROI estimated on fit images).

## Method

Both branches: frozen WideResNet-50 + PatchCore (coreset 25 %, the banks are
small: ~40 images), 256 px. Late fusion standardises each branch's image score
with mean/std of the **normal calibration split** (never test), then
`late_mean = (z_rgb + z_depth)/2` and `late_max = max(z_rgb, z_depth)`.
`orion/fusion/strategies.py` also implements a depth-validity-weighted fusion
and early (concatenated, per-modality L2-normalised) fusion, unit-tested, for
data where the modalities *are* registered.

## Results (image AUROC %, mean ± std over 3 seeds; seed = split + coreset)

| category | RGB | depth | late mean | late max | RGB pix AUROC | RGB AUPRO |
|---|---:|---:|---:|---:|---:|---:|
| spurgear | 91.6 ± 1.8 | 61.9 ± 13.9 | 88.2 ± 3.9 | 85.5 ± 4.5 | 93.1 ± 0.3 | 61.2 ± 1.1 |
| helicalgear2 | 99.2 ± 0.7 | 78.6 ± 4.9 | 98.6 ± 0.7 | 98.1 ± 1.2 | 80.5 ± 0.4 | 29.7 ± 0.9 |
| rackgear | 84.0 ± 4.6 | 77.7 ± 8.4 | **87.6 ± 7.2** | 81.2 ± 9.3 | 83.4 ± 1.9 | 59.7 ± 0.2 |
| spiralgear | 97.9 ± 2.0 | 73.6 ± 6.3 | 95.5 ± 3.1 | 94.1 ± 4.1 | 78.8 ± 1.4 | 55.9 ± 1.6 |
| **mean** | **93.2 ± 2.3** | 73.0 ± 8.4 | 92.5 ± 3.7 | 89.7 ± 4.8 | 83.9 ± 1.0 | 51.6 ± 1.0 |

Paired bootstrap over test images (seed 0, 1000 resamples), image AUROC of
fusion minus the best single modality (always RGB):

| category | late mean: diff [95 % CI] | late max: diff [95 % CI] |
|---|---|---|
| spurgear | -5.9 [-13.2, +0.4] | -10.1 [-20.1, -1.8] |
| helicalgear2 | +0.2 [-1.0, +1.9] | +0.0 [-0.0, +0.0] |
| rackgear | **+5.9 [+0.1, +12.8]** | **+3.4 [+0.3, +7.4]** |
| spiralgear | -0.4 [-2.7, +1.4] | -2.4 [-5.8, -0.2] |

## Answer to RQ1 on this data

**No, not in general.** Mean-fusion is statistically indistinguishable from
RGB alone on 2 categories, significantly better on rackgear (+5.9 pp, CI
excludes 0) and worse on spurgear; max-fusion is worse on 2 of 4. The reason
is visible in the per-branch numbers: the depth branch is weak (73 % AUROC,
high variance across splits) because the depth crops are dominated by the
fixture plate and sensor noise, and without registration a defect cannot be
localised in depth. Fusion helps exactly where depth carries information RGB
lacks (rackgear: long dark part where colour contrast is low, RGB 84 %).

This is a real, negative-leaning result and it is kept. What it implies:

* fusion requires a *competent* second modality; equal-weight late fusion of
  a weak branch dilutes a strong one (mean) or injects its false alarms (max);
* the next step is a **registered** RGB-D dataset (MVTec 3D-AD via the
  official form, or 3D-ADAM's raw release with calibration) so that the
  already implemented pixel-level and early fusion can be evaluated;
* confidence-weighted fusion (weight a branch by its validation
  separability) is the Month-3 candidate, to be selected on calibration data.

## Localisation note

RGB pixel AUROC 84 % / AUPRO 52 % is far below MVTec levels: the parts fill
only part of the 55 % centre crop, defects are thin printing artefacts, and
banks contain ~40 images. The RGB detector *ranks* images well (93 %) but
localises poorly; increasing resolution on the part ROI is the obvious fix.
