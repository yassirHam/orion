# ORION Month 2 — Vision-language models for inspection

Two questions: (1) can language (text prompts) detect and localise defects
with zero or few normal images, and does it add to visual few-shot memory?
(2) can a small generative VLM act as an inspector, and how should it be used?

## 1. CLIP zero-/few-shot detection and vision-language fusion

Implementation `orion/vlm/clip_anomaly.py`, runner `scripts/run_clip.py`,
config `configs/m2_clip.yaml`, final run
`20261030-194345_m2_clip_vl_fusion_6ba7844424b8`. One frozen CLIP ViT-B/16
(`openai/clip-vit-base-patch16`, pinned to the Hub's safetensors conversion
`5ef227a7…`, no pickle load), no gradient step, no defective image used.

* **language (0-shot)**: compositional prompt ensemble (7 normal + 5
  anomalous states x 22 templates, WinCLIP) -> two text prototypes; image
  score = softmax(100 cos)[anomalous]. Dense map via the MaskCLIP value path
  (last block's attention bypassed so patch tokens align with text).
* **vision (k-shot)**: k normal images' layer-6/9 patch tokens as memory,
  score = (1 - max cosine) / 2.
* **fusion**: each branch z-scored with statistics of the **k shots only**
  (language: the shots' own scores; vision: leave-one-out, or a re-encoded
  mirror image for k = 1), then averaged. The naive average of raw scores
  is kept as an ablation.

k shots and seeds 0/1/2 (which normal images are the references); mean over seeds, %:

| category | language 0-shot | vision 1-shot | naive fusion 1-shot | **calibrated fusion 1-shot** | vision 4-shot | calibrated fusion 4-shot |
|---|---:|---:|---:|---:|---:|---:|
| **image AUROC, mean** | 84.9 | 91.5 | 90.6 | 90.6 | **93.2** | 93.0 |
| **AUPRO@30 %, mean** | 72.3 | 89.8 | 84.1 | **91.1** | **91.8** | 91.4 |

AUPRO per category:

| category | language 0-shot | vision 1-shot | naive fusion 1-shot | calibrated fusion 1-shot | vision 4-shot | calibrated fusion 4-shot |
|---|---:|---:|---:|---:|---:|---:|
| bottle | 77.0 | 94.9 | 87.9 | 94.6 | 95.4 | 94.6 |
| cable | 44.4 | 86.2 | 64.8 | 84.1 | 88.8 | 84.3 |
| hazelnut | 68.0 | 92.2 | 82.5 | 92.6 | 93.7 | 92.1 |
| metal_nut | 61.8 | 87.2 | 77.9 | 87.2 | 90.3 | 86.6 |
| screw | 82.5 | 73.1 | 86.2 | 83.7 | 79.7 | **87.3** |
| carpet | 77.7 | 96.7 | 92.2 | 96.8 | 96.6 | 96.7 |
| leather | 94.2 | 98.5 | 97.2 | 98.5 | 98.5 | 98.4 |

Findings:

1. **Language alone is a usable 0-shot detector on textures** (carpet 99.2,
   leather 99.9 image AUROC) and weak on objects with fine structure
   (screw 58.6, cable 74.8). No reference image at all is needed.
2. **A single normal image beats language everywhere except screw**
   (vision 1-shot 91.5 vs 84.9 image AUROC, 89.8 vs 72.3 AUPRO).
3. **My first fusion was wrong, and the ablation shows why.** Averaging raw
   scores (`naive`) *lowered* AUPRO from 89.8 to 84.1: the language softmax
   lives in ~[0.5, 1] and the vision score in ~[0.1, 0.3], so the noisier
   language map dominated. Standardising each branch with statistics of the
   shots fixes it: calibrated 1-shot fusion reaches **91.1 AUPRO (+1.3 over
   vision alone)**, and it lifts screw from 73.1 to 83.7 — the category where
   the visual memory is weakest and language helps.
4. **Language stops helping once a few images exist**: at 4 shots calibrated
   fusion (91.4) is within noise of vision alone (91.8) on average, only screw
   still gains (+7.6). Text is a prior for the data-poor regime.
5. **Image-level calibration is undefined at k = 1** (one score -> no
   spread), so 1-shot image AUROC of calibrated and naive fusion are identical
   by construction (documented in code). It works from k = 2.
6. Context: all of this is below a full-shot PatchCore (99.2 image AUROC,
   93.6 AUPRO in Month 1) that uses ~200 normal images instead of 1-4.

## 2. Generative VLM as an inspector (SmolVLM-256M-Instruct)

`orion/vlm/vqa.py`, `scripts/run_vqa.py`, run
`20261030-190419_m2_vlm_vqa_602815f0737b`. Model pinned to `7e3e67ed…`
(Apache-2.0, 256 M parameters, runs on CPU at 3-4.5 s/image). The question
"Is there any defect, damage or anomaly on the <object>? Answer yes or no." is
scored from the **next-token logits** (P(yes) over the yes/no token sets), which
gives a continuous score and an AUROC instead of brittle string parsing.

Stratified subset, 10 good + 10 defective per category (seed 0), same images
for both systems:

| category | VLM AUROC | PatchCore AUROC | VLM acc @0.5 | mean P(defect) good / defective |
|---|---:|---:|---:|---|
| bottle | 0.490 | 1.000 | 0.55 | 0.34 / 0.35 |
| cable | 0.690 | 0.980 | 0.65 | 0.44 / 0.50 |
| hazelnut | 0.700 | 1.000 | 0.55 | 0.81 / 0.89 |
| metal_nut | 0.370 | 1.000 | 0.45 | 0.73 / 0.69 |
| screw | 0.770 | 0.980 | 0.70 | 0.50 / 0.63 |
| carpet | 0.680 | 1.000 | 0.55 | 0.30 / 0.34 |
| leather | 0.970 | 1.000 | 0.85 | 0.31 / 0.57 |
| **mean** | **0.667** | **0.994** | 0.61 | |

The small VLM is close to chance on 5 of 7 categories and *below* chance on
metal_nut; it is not a detector. Grounded reports
(`inspection_reports.json`, 14 reports) therefore follow a strict division
of labour: **PatchCore decides** (score vs. threshold calibrated on normal
images) and points at regions; the VLM only **describes the crop** around the
top region. Example outputs on true defects: carpet "a small, dark circle is
present in the center of the carpet", hazelnut "a 'U' shaped defect",
bottle "a dark, brownish-black stain in the center" — and hallucinations such
as cable "the cable is missing". Descriptions are labelled as model output in
the report and never change the verdict.

Next step (needs bandwidth, not code): the same harness with Qwen3-VL-2B
(Apache-2.0, ~4 GB). At the ~50 kB/s measured from the model hub during this
work the download alone would take ~22 h, so it was not run.

## Reproduce

```bash
python -m scripts.fetch_models --only clip smolvlm
python -m scripts.run_clip --config configs/m2_clip.yaml
python -m scripts.run_vqa --config configs/m2_vqa.yaml   # needs the Month-1 run in patchcore_run
```
