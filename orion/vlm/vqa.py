"""Generative VLM for industrial inspection (O3.3).

Two uses of a small instruction-tuned VLM (default SmolVLM-256M-Instruct,
Apache-2.0, runs on CPU):

1. **VQA as a detector** — ask "Is there any defect ...? Answer yes or no."
   and read the *next-token logits* instead of generated text:
   P(defect) = softmax([logit("Yes"), logit("No")])[0]. A continuous score
   allows AUROC (comparable to every other detector) and avoids brittle
   string parsing.
2. **Grounded inspection report** — the vision detector (PatchCore) decides
   *whether* and *where*; the VLM only describes the cropped region the
   detector points at. The language model never overrides the calibrated
   detector decision, which keeps the report's verdict auditable.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image

DEFAULT_MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"
DEFAULT_REVISION = "7e3e67edbbed1bf9888184d9df282b700a323964"


@dataclass
class VQAResult:
    p_defect: float
    answer: str


class VLMInspector:
    def __init__(self, model_id: str = DEFAULT_MODEL, revision: str | None = DEFAULT_REVISION,
                 threads: int | None = None):
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if threads:
            torch.set_num_threads(threads)
        self.processor = AutoProcessor.from_pretrained(model_id, revision=revision)
        # one 512 px tile per image (no splitting into sub-tiles): ~64 visual tokens
        if hasattr(self.processor, "image_processor"):
            self.processor.image_processor.do_image_splitting = False
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_id, revision=revision, dtype=torch.float32).eval()
        tok = self.processor.tokenizer
        self.yes_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("Yes", " Yes", "yes", " yes")})
        self.no_ids = sorted({tok.encode(w, add_special_tokens=False)[0] for w in ("No", " No", "no", " no")})

    def _inputs(self, image: Image.Image, question: str):
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)
        return self.processor(text=prompt, images=[image], return_tensors="pt")

    @torch.no_grad()
    def p_yes(self, image: Image.Image, question: str) -> float:
        inputs = self._inputs(image, question)
        logits = self.model(**inputs).logits[0, -1]
        yes = torch.logsumexp(logits[self.yes_ids], 0)
        no = torch.logsumexp(logits[self.no_ids], 0)
        return float(torch.softmax(torch.stack([yes, no]), 0)[0])

    @torch.no_grad()
    def describe(self, image: Image.Image, question: str, max_new_tokens: int = 48) -> str:
        inputs = self._inputs(image, question)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        text = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return text.strip()


def defect_question(object_name: str) -> str:
    return (f"This is a photo of a {object_name} on an industrial inspection line. "
            f"Is there any defect, damage or anomaly on the {object_name}? Answer yes or no.")


def crop_region(image: Image.Image, box: list[int], map_size: int, pad: float = 0.35,
                min_side: int = 96) -> Image.Image:
    """Crop the original image around a detector box given in anomaly-map coordinates."""
    w, h = image.size
    sx, sy = w / map_size, h / map_size
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2 * sx, (y0 + y1) / 2 * sy
    side = max((x1 - x0) * sx, (y1 - y0) * sy, min_side) * (1 + 2 * pad)
    left, top = max(0, cx - side / 2), max(0, cy - side / 2)
    return image.crop((int(left), int(top), int(min(w, left + side)), int(min(h, top + side))))


def inspection_report(category: str, path: str, score: float, threshold: float,
                      boxes: list[dict], map_size: int, vlm: VLMInspector | None) -> dict:
    """Structured, auditable report: detector verdict + evidence + VLM description."""
    decision = "defective" if score >= threshold else "good"
    report = {
        "image": path,
        "object": category,
        "decision": decision,
        "anomaly_score": round(float(score), 4),
        "threshold": round(float(threshold), 4),
        "decided_by": "patchcore (calibrated on normal parts only)",
        "regions": [{"box_xyxy_map": b["box"], "area_px": b["area"], "peak_score": round(b["score"], 4)}
                    for b in boxes[:3]],
    }
    if vlm is not None and decision == "defective" and boxes:
        img = Image.open(path).convert("RGB")
        crop = crop_region(img, boxes[0]["box"], map_size)
        report["vlm_description"] = vlm.describe(
            crop, f"This is a close-up of a {category}. Describe the visible defect in one short sentence.")
        report["vlm_p_defect_full_image"] = round(vlm.p_yes(img, defect_question(category)), 4)
        report["vlm_model"] = DEFAULT_MODEL
    return report


def stratified_subset(labels: np.ndarray, per_class: int, seed: int = 0) -> np.ndarray:
    rng = np.random.RandomState(seed)
    idx = []
    for c in np.unique(labels):
        cand = np.nonzero(labels == c)[0]
        idx += rng.choice(cand, min(per_class, cand.size), replace=False).tolist()
    return np.array(sorted(idx))
