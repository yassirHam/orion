"""Jalal Rotation 2 — Predictive Maintenance RL Policy in Digital-Twin Simulation.

PDF Repartition (Pages 2 & 3):
- "J Jalal — Rotation : entraîne un encodeur vision et une politique RL simple."
- "L'agent de RL est entraîné uniquement en simulation (jumeau numérique)."

Implements a C-MAPSS-inspired stochastic turbofan degradation digital twin
(``TurbineDigitalTwinEnv``) and compares two RL agents (``TabularQAgent`` and
PyTorch ``DQNAgent``) against two standard industrial baselines:
- ``ReactivePolicy`` (run-to-failure)
- ``PreventiveThresholdPolicy`` (maintain when estimated RUL <= tau)
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import random
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from orion.reproducibility import set_seed


@dataclass
class TwinConfig:
    max_steps: int = 120
    init_health_range: tuple[float, float] = (0.88, 1.0)
    base_wear: float = 0.012
    wear_noise: float = 0.004
    accel_wear: float = 0.025
    sensor_noise: float = 0.05
    operate_reward: float = 2.0
    inspect_cost: float = 1.2
    preventive_cost: float = 18.0
    failure_penalty: float = 80.0


class TurbineDigitalTwinEnv:
    """Stochastic industrial degradation MDP (simulation only).

    State vector (4-D, normalized to ~[0, 1]):
        [noisy_health_index, normalized_cycle, wear_rate_estimate, inspection_confidence]
    Actions:
        0 = CONTINUE operating
        1 = INSPECT (reduces observation noise, small cost)
        2 = PREVENTIVE_MAINTAIN (resets health to ~0.98, planned downtime cost)
    """

    def __init__(self, cfg: TwinConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or TwinConfig()
        self.rng = np.random.default_rng(seed)
        self.health = 1.0
        self.step_idx = 0
        self.last_wear = self.cfg.base_wear
        self.inspected_recently = 0.0
        self.failures = 0
        self.maintenances = 0

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.health = float(self.rng.uniform(*self.cfg.init_health_range))
        self.step_idx = 0
        self.last_wear = self.cfg.base_wear
        self.inspected_recently = 0.0
        self.failures = 0
        self.maintenances = 0
        return self._observe()

    def _observe(self) -> np.ndarray:
        noise_scale = self.cfg.sensor_noise * (0.25 if self.inspected_recently > 0.5 else 1.0)
        obs_health = float(np.clip(self.health + self.rng.normal(0.0, noise_scale), 0.0, 1.0))
        norm_step = float(self.step_idx / max(self.cfg.max_steps, 1))
        norm_wear = float(np.clip(self.last_wear / 0.06, 0.0, 1.0))
        return np.array([obs_health, norm_step, norm_wear, self.inspected_recently], dtype=np.float32)

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict[str, Any]]:
        self.step_idx += 1
        info: dict[str, Any] = {"failed": False, "maintained": False}

        if action == 2:  # Preventive maintenance
            self.health = float(self.rng.uniform(0.95, 1.0))
            self.last_wear = self.cfg.base_wear
            self.inspected_recently = 1.0
            self.maintenances += 1
            info["maintained"] = True
            reward = -self.cfg.preventive_cost
        else:
            # Accelerating wear as health drops (bathtub/C-MAPSS exponential wear)
            wear = (
                self.cfg.base_wear
                + self.cfg.accel_wear * ((1.0 - self.health) ** 2)
                + float(self.rng.normal(0.0, self.cfg.wear_noise))
            )
            wear = max(0.002, wear)
            self.last_wear = wear
            self.health -= wear

            if action == 1:  # Inspect while running
                self.inspected_recently = 1.0
                reward = self.cfg.operate_reward - self.cfg.inspect_cost
            else:  # Continue
                self.inspected_recently = max(0.0, self.inspected_recently - 0.5)
                reward = self.cfg.operate_reward

            if self.health <= 0.0:
                self.failures += 1
                info["failed"] = True
                reward -= self.cfg.failure_penalty
                # Forced corrective replacement after failure
                self.health = float(self.rng.uniform(0.92, 0.98))
                self.last_wear = self.cfg.base_wear

        done = self.step_idx >= self.cfg.max_steps
        return self._observe(), float(reward), done, info


class ReactivePolicy:
    """Baseline 1: run-to-failure (never performs preventive maintenance)."""

    name = "reactive"

    def act(self, state: np.ndarray) -> int:
        return 0


class PreventiveThresholdPolicy:
    """Baseline 2: maintain whenever observed health drops below a fixed threshold."""

    name = "threshold"

    def __init__(self, health_threshold: float = 0.25) -> None:
        self.health_threshold = health_threshold

    def act(self, state: np.ndarray) -> int:
        return 2 if float(state[0]) <= self.health_threshold else 0


class TabularQAgent:
    """Discretized-state Tabular Q-Learning agent."""

    name = "tabular_q"

    def __init__(self, n_health_bins: int = 12, lr: float = 0.15, gamma: float = 0.95) -> None:
        self.n_health_bins = n_health_bins
        self.lr = lr
        self.gamma = gamma
        self.q = np.zeros((n_health_bins, 2, 3), dtype=np.float32)

    def _bin(self, state: np.ndarray) -> tuple[int, int]:
        h_bin = int(np.clip(state[0] * self.n_health_bins, 0, self.n_health_bins - 1))
        insp_bin = 1 if state[3] > 0.5 else 0
        return h_bin, insp_bin

    def act(self, state: np.ndarray, eps: float = 0.0, rng: random.Random | None = None) -> int:
        if eps > 0.0 and rng is not None and rng.random() < eps:
            return rng.randrange(3)
        h, i = self._bin(state)
        return int(np.argmax(self.q[h, i]))

    def train(self, env: TurbineDigitalTwinEnv, episodes: int = 300, seed: int = 0) -> None:
        rng = random.Random(seed)
        for ep in range(episodes):
            eps = max(0.05, 1.0 - ep / (0.8 * episodes))
            s = env.reset(seed=seed * 10000 + ep)
            done = False
            while not done:
                a = self.act(s, eps=eps, rng=rng)
                ns, r, done, _ = env.step(a)
                h, i = self._bin(s)
                nh, ni = self._bin(ns)
                target = r + (0.0 if done else self.gamma * float(np.max(self.q[nh, ni])))
                self.q[h, i, a] += self.lr * (target - self.q[h, i, a])
                s = ns


class _QNet(nn.Module):
    def __init__(self, state_dim: int = 4, hidden: int = 64, n_actions: int = 3) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DQNAgent:
    """Compact Double Deep Q-Network with experience replay, reward scaling, and target net."""

    name = "dqn"

    def __init__(self, lr: float = 2e-3, gamma: float = 0.95, hidden: int = 64, reward_scale: float = 20.0) -> None:
        self.gamma = gamma
        self.reward_scale = reward_scale
        self.q_net = _QNet(4, hidden, 3)
        self.target_net = _QNet(4, hidden, 3)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.opt = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer: deque[tuple[np.ndarray, int, float, np.ndarray, float]] = deque(maxlen=8000)

    def act(self, state: np.ndarray, eps: float = 0.0, rng: random.Random | None = None) -> int:
        if eps > 0.0 and rng is not None and rng.random() < eps:
            return rng.randrange(3)
        with torch.no_grad():
            q = self.q_net(torch.from_numpy(state).unsqueeze(0))
            return int(q.argmax(dim=1).item())

    def train(self, env: TurbineDigitalTwinEnv, episodes: int = 200, batch_size: int = 64, seed: int = 0) -> None:
        set_seed(seed)
        rng = random.Random(seed)
        step_count = 0
        for ep in range(episodes):
            eps = max(0.05, 1.0 - ep / (0.70 * episodes))
            s = env.reset(seed=seed * 20000 + ep)
            done = False
            while not done:
                a = self.act(s, eps=eps, rng=rng)
                ns, r, done, _ = env.step(a)
                self.buffer.append((s, a, r / self.reward_scale, ns, 1.0 if done else 0.0))
                s = ns
                step_count += 1

                if len(self.buffer) >= batch_size and step_count % 4 == 0:
                    batch = rng.sample(self.buffer, batch_size)
                    sb = torch.from_numpy(np.array([b[0] for b in batch], dtype=np.float32))
                    ab = torch.tensor([b[1] for b in batch], dtype=torch.long)
                    rb = torch.tensor([b[2] for b in batch], dtype=torch.float32)
                    nsb = torch.from_numpy(np.array([b[3] for b in batch], dtype=np.float32))
                    db = torch.tensor([b[4] for b in batch], dtype=torch.float32)

                    q_pred = self.q_net(sb).gather(1, ab.unsqueeze(1)).squeeze(1)
                    with torch.no_grad():
                        # Double DQN: online net selects action, target net evaluates value
                        next_act = self.q_net(nsb).argmax(dim=1, keepdim=True)
                        q_next = self.target_net(nsb).gather(1, next_act).squeeze(1)
                        q_targ = rb + self.gamma * (1.0 - db) * q_next
                    loss = F.mse_loss(q_pred, q_targ)
                    self.opt.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.q_net.parameters(), 5.0)
                    self.opt.step()

                if step_count % 120 == 0:
                    self.target_net.load_state_dict(self.q_net.state_dict())


def evaluate_policy(
    policy: Any,
    cfg: TwinConfig | None = None,
    n_episodes: int = 50,
    seed: int = 100,
) -> dict[str, float]:
    """Evaluate a maintenance policy on held-out simulation episodes."""
    env = TurbineDigitalTwinEnv(cfg=cfg, seed=seed)
    rewards, failures, maints = [], [], []
    for ep in range(n_episodes):
        s = env.reset(seed=seed * 1000 + ep)
        done = False
        ep_r = 0.0
        while not done:
            a = policy.act(s)
            s, r, done, _ = env.step(a)
            ep_r += r
        rewards.append(ep_r)
        failures.append(env.failures)
        maints.append(env.maintenances)
    return {
        "mean_reward": float(np.mean(rewards)),
        "std_reward": float(np.std(rewards)),
        "mean_failures": float(np.mean(failures)),
        "mean_maintenances": float(np.mean(maints)),
    }


def run_rl_rotation(
    seed: int = 0,
    tabular_episodes: int = 300,
    dqn_episodes: int = 180,
    eval_episodes: int = 50,
) -> dict[str, dict[str, float]]:
    """Train RL agents in simulation and compare against reactive & threshold baselines."""
    cfg = TwinConfig()
    eval_seed = 9000 + seed

    reactive = ReactivePolicy()
    threshold = PreventiveThresholdPolicy(health_threshold=0.22)

    tab_env = TurbineDigitalTwinEnv(cfg=cfg, seed=seed)
    tab = TabularQAgent()
    tab.train(tab_env, episodes=tabular_episodes, seed=seed)

    dqn_env = TurbineDigitalTwinEnv(cfg=cfg, seed=seed + 17)
    dqn = DQNAgent()
    dqn.train(dqn_env, episodes=dqn_episodes, seed=seed)

    return {
        "reactive": evaluate_policy(reactive, cfg=cfg, n_episodes=eval_episodes, seed=eval_seed),
        "threshold": evaluate_policy(threshold, cfg=cfg, n_episodes=eval_episodes, seed=eval_seed),
        "tabular_q": evaluate_policy(tab, cfg=cfg, n_episodes=eval_episodes, seed=eval_seed),
        "dqn": evaluate_policy(dqn, cfg=cfg, n_episodes=eval_episodes, seed=eval_seed),
    }
