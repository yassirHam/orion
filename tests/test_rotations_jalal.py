"""Tests for ORION Month 4 — Jalal's rotations (Vision Encoder & RL Digital Twin)."""
from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.rotations.rl_maintenance import (  # noqa: E402
    DQNAgent,
    PreventiveThresholdPolicy,
    ReactivePolicy,
    TabularQAgent,
    TurbineDigitalTwinEnv,
    evaluate_policy,
)
from orion.rotations.vision_encoder import IndustrialVisionEncoder, supcon_loss  # noqa: E402


def test_vision_encoder_outputs_unit_norm_embeddings_and_valid_supcon():
    model = IndustrialVisionEncoder(emb_dim=64, num_classes=2)
    x = torch.randn(8, 3, 64, 64)
    y = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1])
    logits, z = model(x)
    assert logits.shape == (8, 2)
    assert z.shape == (8, 64)
    assert torch.allclose(z.norm(dim=-1), torch.ones(8), atol=1e-5)
    loss = supcon_loss(z, y)
    assert torch.isfinite(loss) and loss.item() > 0


def test_digital_twin_env_and_rl_agents_beat_reactive_baseline():
    env = TurbineDigitalTwinEnv(seed=0)
    s = env.reset(seed=0)
    assert s.shape == (4,)

    tab = TabularQAgent()
    tab.train(TurbineDigitalTwinEnv(seed=0), episodes=150, seed=0)
    dqn = DQNAgent()
    dqn.train(TurbineDigitalTwinEnv(seed=1), episodes=60, seed=0)

    r_react = evaluate_policy(ReactivePolicy(), n_episodes=20, seed=42)
    r_thr = evaluate_policy(PreventiveThresholdPolicy(0.22), n_episodes=20, seed=42)
    r_tab = evaluate_policy(tab, n_episodes=20, seed=42)
    r_dqn = evaluate_policy(dqn, n_episodes=20, seed=42)

    assert r_thr["mean_reward"] > r_react["mean_reward"]
    assert r_tab["mean_reward"] > r_react["mean_reward"]
    assert r_dqn["mean_failures"] <= r_react["mean_failures"]
