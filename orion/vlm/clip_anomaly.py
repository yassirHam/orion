"""CLIP-based zero-/few-shot anomaly detection and vision-language fusion (O3.1).

Three score sources, all in [0, 1] and all from one frozen CLIP ViT-B/16:

* **language (zero-shot)** — image embedding vs. two text prototypes built
  from a compositional prompt ensemble (WinCLIP, Jeong et al., CVPR 2023):
  ``state`` words ("flawless", "damaged", ...) x ``templates`` ("a photo of
  the {}.", ...). Score = softmax(100 * [cos_normal, cos_anomalous])[1].
* **language map (zero-shot localisation)** — CLIP's patch tokens are not
  aligned with text after the last attention block. Following MaskCLIP (Zhou
  et al., ECCV 2022) the last block's query-key attention is bypassed: each
  patch's *value* embedding goes through out-proj, post-LayerNorm and the
  visual projection, which yields text-aligned dense features.
* **vision (few-shot)** — patch tokens of intermediate layers for k normal
  reference images form a memory; a test patch's score is
  (1 - max cosine similarity) / 2 (WinCLIP+ "vision-based" branch).

Fusion (WinCLIP+): image score = mean(language score, max vision-map score);
pixel map = mean(language map, vision map). No anomalous image is ever used.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

NORMAL_STATES = [
    "{}", "flawless {}", "perfect {}", "unblemished {}",
    "{} without flaw", "{} without defect", "{} without damage",
]
ANOMALOUS_STATES = [
    "damaged {}", "broken {}", "{} with flaw", "{} with defect", "{} with damage",
]
TEMPLATES = [
    "a cropped photo of the {}.", "a cropped photo of a {}.", "a close-up photo of a {}.",
    "a close-up photo of the {}.", "a bright photo of a {}.", "a bright photo of the {}.",
    "a dark photo of the {}.", "a dark photo of a {}.", "a jpeg corrupted photo of a {}.",
    "a jpeg corrupted photo of the {}.", "a blurry photo of the {}.", "a blurry photo of a {}.",
    "a photo of a {}.", "a photo of the {}.", "a photo of a small {}.", "a photo of the small {}.",
    "a photo of a large {}.", "a photo of the large {}.", "a photo of the {} for visual inspection.",
    "a photo of a {} for visual inspection.", "a photo of the {} for anomaly detection.",
    "a photo of a {} for anomaly detection.",
]

# Human-readable object names for the prompts (MVTec folder names are terse).
OBJECT_NAMES = {
    "bottle": "bottle", "cable": "cable", "capsule": "capsule", "carpet": "carpet",
    "grid": "grid", "hazelnut": "hazelnut", "leather": "leather", "metal_nut": "metal nut",
    "pill": "pill", "screw": "screw", "tile": "tile", "toothbrush": "toothbrush",
    "transistor": "transistor", "wood": "wood", "zipper": "zipper",
}


@dataclass
class ClipOutputs:
    image_embed: torch.Tensor      # [B, E] normalised
    dense_embed: torch.Tensor      # [B, N, E] normalised MaskCLIP patch embeddings
    mid_tokens: list[torch.Tensor] # per layer [B, N, D] normalised raw patch tokens
    grid: int


class ClipAnomaly:
    def __init__(self, model_id: str = "openai/clip-vit-base-patch16",
                 mid_layers: tuple[int, ...] = (6, 9), device: str = "cpu",
                 revision: str | None = "5ef227a78de3f75873f373246dac80def63b0003"):
        from transformers import CLIPModel, CLIPTokenizer

        # Pinned: the Hub's safetensors conversion of the original OpenAI weights.
        self.model = CLIPModel.from_pretrained(model_id, revision=revision).eval().to(device)
        self.tokenizer = CLIPTokenizer.from_pretrained(model_id, revision=revision)
        self.device = device
        self.mid_layers = mid_layers
        self.patch = self.model.config.vision_config.patch_size
        self.image_size = self.model.config.vision_config.image_size
        self._text_cache: dict[str, torch.Tensor] = {}

    # ------------------------------------------------------------- text side
    @torch.no_grad()
    def text_prototypes(self, object_name: str) -> torch.Tensor:
        """[2, E]: normalised mean embedding of normal / anomalous prompt sets."""
        if object_name in self._text_cache:
            return self._text_cache[object_name]
        protos = []
        for states in (NORMAL_STATES, ANOMALOUS_STATES):
            prompts = [t.format(s.format(object_name)) for s in states for t in TEMPLATES]
            tok = self.tokenizer(prompts, padding=True, return_tensors="pt").to(self.device)
            emb = self.model.get_text_features(**tok)
            emb = emb.pooler_output if hasattr(emb, "pooler_output") else emb
            emb = F.normalize(emb, dim=-1).mean(0)
            protos.append(F.normalize(emb, dim=-1))
        out = torch.stack(protos)
        self._text_cache[object_name] = out
        return out

    # ----------------------------------------------------------- image side
    @torch.no_grad()
    def encode(self, pixel_values: torch.Tensor) -> ClipOutputs:
        vm = self.model.vision_model
        out = vm(pixel_values=pixel_values.to(self.device), output_hidden_states=True)
        hs = out.hidden_states                          # embeddings + one per layer
        pooled = out.pooler_output                      # post-LN CLS
        image_embed = F.normalize(self.model.visual_projection(pooled), dim=-1)

        # MaskCLIP value path through the LAST encoder layer.
        last = vm.encoder.layers[-1]
        h = hs[-2]                                      # input of the last layer
        attn = last.self_attn
        v = attn.v_proj(last.layer_norm1(h))
        v = attn.out_proj(v)
        dense = vm.post_layernorm(v[:, 1:, :])
        dense_embed = F.normalize(self.model.visual_projection(dense), dim=-1)

        mid = [F.normalize(hs[i][:, 1:, :], dim=-1) for i in self.mid_layers]
        grid = int(round(dense_embed.shape[1] ** 0.5))
        return ClipOutputs(image_embed, dense_embed, mid, grid)

    # --------------------------------------------------------------- scores
    def language_scores(self, enc: ClipOutputs, object_name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """(image score [B], patch map [B, g, g]) from text prompts only (zero-shot)."""
        t = self.text_prototypes(object_name)                     # [2, E]
        logit_scale = 100.0
        img = torch.softmax(logit_scale * enc.image_embed @ t.T, dim=-1)[:, 1]
        dense = torch.softmax(logit_scale * enc.dense_embed @ t.T, dim=-1)[..., 1]
        return img, dense.reshape(-1, enc.grid, enc.grid)

    @staticmethod
    def build_memory(support: list[ClipOutputs]) -> list[torch.Tensor]:
        """Per mid layer: [k*N, D] normalised patch tokens of the normal shots."""
        layers = len(support[0].mid_tokens)
        return [torch.cat([s.mid_tokens[li].reshape(-1, s.mid_tokens[li].shape[-1]) for s in support])
                for li in range(layers)]

    @staticmethod
    def vision_map(enc: ClipOutputs, memory: list[torch.Tensor]) -> torch.Tensor:
        """[B, g, g] few-shot visual anomaly map, averaged over mid layers."""
        maps = []
        for tokens, mem in zip(enc.mid_tokens, memory, strict=True):
            sim = torch.einsum("bnd,md->bnm", tokens, mem).max(-1).values   # [B, N]
            maps.append((1.0 - sim) / 2.0)
        m = torch.stack(maps).mean(0)
        return m.reshape(-1, enc.grid, enc.grid)

    def shot_statistics(self, support: list[ClipOutputs], object_name: str,
                        mirrored: ClipOutputs | None = None) -> dict:
        """Normal-score statistics from the k reference shots only (no test data).

        * language branch: the shots' own image scores / dense maps;
        * vision branch: leave-one-out maps (each shot against the others); for
          k = 1 the *re-encoded* horizontally flipped shot is scored against the
          shot itself, the closest normal "other view" available without extra data.
        Returned as (mean, std) pairs used to z-score both branches before
        fusing them - averaging the raw scores lets the branch with the larger
        spread dominate (language softmax in ~[0.5, 1] vs vision in ~[0.1, 0.3]).
        """
        lang_i, lang_m = [], []
        for s in support:
            i, m = self.language_scores(s, object_name)
            lang_i.append(i)
            lang_m.append(m)
        lang_i, lang_m = torch.cat(lang_i), torch.cat(lang_m)
        vis_i, vis_m = [], []
        if len(support) >= 2:
            for j, s in enumerate(support):
                mem = self.build_memory([o for k, o in enumerate(support) if k != j])
                v = self.vision_map(s, mem)
                vis_m.append(v)
                vis_i.append(v.flatten(1).max(1).values)
        else:
            if mirrored is None:
                raise ValueError("k = 1 needs the encoded mirrored shot (encode(pixel_values.flip(-1)))")
            mem = self.build_memory(support)
            v = self.vision_map(mirrored, mem)
            vis_m.append(v)
            vis_i.append(v.flatten(1).max(1).values)
        vis_i, vis_m = torch.cat(vis_i), torch.cat(vis_m)

        def ms(t: torch.Tensor) -> tuple[float, float]:
            # With one sample there is no spread: std falls back to 1, i.e. the
            # branch is only mean-centred. At k = 1 the *image-level* fusion is
            # therefore equivalent to the naive sum (documented in docs/month2_vlm.md);
            # pixel-level statistics always have g*g samples and are well defined.
            if t.numel() < 2:
                return float(t.mean()), 1.0
            return float(t.mean()), float(t.std(unbiased=False)) + 1e-6

        return {"lang_img": ms(lang_i), "lang_pix": ms(lang_m), "vis_img": ms(vis_i), "vis_pix": ms(vis_m)}


def upsample(maps: torch.Tensor, size: int, sigma: float = 4.0) -> torch.Tensor:
    from torchvision.transforms.functional import gaussian_blur

    out = F.interpolate(maps[:, None].float(), size=(size, size), mode="bilinear", align_corners=False)
    if sigma > 0:
        k = 2 * int(4 * sigma + 0.5) + 1
        out = gaussian_blur(out, kernel_size=[k, k], sigma=[sigma, sigma])
    return out[:, 0]
