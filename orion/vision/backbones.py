"""Frozen patch-feature extractors (O2.2).

Every extractor maps a normalised image batch ``[B,3,H,W]`` to a dense grid of
patch descriptors ``[B,D,h,w]``. The memory-bank methods in
:mod:`orion.vision.patchcore` are backbone-agnostic, so CNN and ViT features
can be compared under the *same* detector — which is the point of the
CNN-vs-ViT experiment.

* ``wrn50``   — WideResNet-50-2 (ImageNet), layer2 + layer3, 3x3 local
  average aggregation, layer3 upsampled to layer2 stride (8) and concatenated:
  1536-d descriptors, the PatchCore recipe (Roth et al., CVPR 2022).
* ``dinov2_s`` / ``dinov2_b`` — self-supervised DINOv2 ViT-S/14 or ViT-B/14
  (Oquab et al., 2023) last-layer patch tokens (CLS and register tokens
  dropped), stride 14. Self-supervised ViT patch tokens are known to be strong
  zero-training anomaly descriptors (AnomalyDINO, Damm et al., WACV 2025).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PatchExtractor(nn.Module):
    name: str = "base"
    stride: int = 1
    dim: int = 0

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:  # pragma: no cover - interface
        raise NotImplementedError


class WideResNetPatches(PatchExtractor):
    name = "wrn50"
    stride = 8
    dim = 1536

    def __init__(self, pretrained: bool = True):
        super().__init__()
        from torchvision import models

        weights = models.Wide_ResNet50_2_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.wide_resnet50_2(weights=weights)
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu, net.maxpool, net.layer1)
        self.layer2 = net.layer2
        self.layer3 = net.layer3
        self.pool = nn.AvgPool2d(kernel_size=3, stride=1, padding=1)
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f2 = self.layer2(self.stem(x))
        f3 = self.layer3(f2)
        f2 = self.pool(f2)
        f3 = self.pool(f3)
        f3 = F.interpolate(f3, size=f2.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([f2, f3], dim=1)


class DinoV2Patches(PatchExtractor):
    stride = 14

    _MODELS = {
        "dinov2_s": ("facebook/dinov2-small", 384),
        "dinov2_b": ("facebook/dinov2-base", 768),
    }

    def __init__(self, variant: str = "dinov2_s"):
        super().__init__()
        from transformers import AutoModel

        repo, dim = self._MODELS[variant]
        self.name = variant
        self.dim = dim
        self.model = AutoModel.from_pretrained(repo)
        self.n_prefix = 1 + int(getattr(self.model.config, "num_register_tokens", 0) or 0)
        self.eval().requires_grad_(False)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, _, h, w = x.shape
        if h % self.stride or w % self.stride:
            raise ValueError(f"input {h}x{w} must be a multiple of the ViT patch size {self.stride}")
        tokens = self.model(pixel_values=x).last_hidden_state[:, self.n_prefix:, :]
        gh, gw = h // self.stride, w // self.stride
        return tokens.transpose(1, 2).reshape(b, self.dim, gh, gw)


def build_extractor(name: str) -> PatchExtractor:
    name = name.lower()
    if name == "wrn50":
        return WideResNetPatches()
    if name in DinoV2Patches._MODELS:
        return DinoV2Patches(name)
    raise ValueError(f"unknown backbone '{name}' (wrn50 | dinov2_s | dinov2_b)")
