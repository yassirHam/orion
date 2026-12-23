"""Digital-twin Reinforcement Learning policies (Actor-Critic PPO-style + Double-DQN + baselines)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from orion.rotations.rl_maintenance import (
    DQNAgent,
    PreventiveThresholdPolicy,
    ReactivePolicy,
    TabularQAgent,
    TurbineDigitalTwinEnv,
    TwinConfig,
    evaluate_policy,
)


class ActorCriticNet(nn.Module):
    def __init__(self, state_dim: int = 4, n_actions: int = 3, hidden: int = 64):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(state_dim, hidden),
            nn.Tanh(),
            nn.Linear(hidden, hidden),
            nn.Tanh(),
        )
        self.actor = nn.Linear(hidden, n_actions)
        self.critic = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(x)
        return self.actor(h), self.critic(h).squeeze(-1)


def train_ppo(
    env: TurbineDigitalTwinEnv,
    episodes: int = 240,
    seed: int = 0,
    gamma: float = 0.97,
    clip_eps: float = 0.2,
    lr: float = 3e-3,
    ppo_epochs: int = 4,
) -> ActorCriticNet:
    """Train a clipped Proximal Policy Optimization (PPO) agent on the digital-twin MDP."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = ActorCriticNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    batch_episodes = 8

    for batch_start in range(0, episodes, batch_episodes):
        states_l, actions_l, old_lp_l, returns_l, adv_l = [], [], [], [], []
        n_ep = min(batch_episodes, episodes - batch_start)

        for ep in range(n_ep):
            s = env.reset(seed=seed * 5000 + batch_start + ep)
            ep_s, ep_a, ep_lp, ep_r, ep_v = [], [], [], [], []
            done = False
            while not done:
                st = torch.tensor(s, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    logits, val = net(st)
                    dist = torch.distributions.Categorical(logits=logits)
                    a = int(dist.sample().item())
                    lp = float(dist.log_prob(torch.tensor(a)).item())
                s_next, r, done, _ = env.step(a)
                ep_s.append(s)
                ep_a.append(a)
                ep_lp.append(lp)
                ep_r.append(r / 20.0)
                ep_v.append(float(val.item()))
                s = s_next

            # Compute discounted returns and advantages
            g = 0.0
            rets = []
            for r in reversed(ep_r):
                g = r + gamma * g
                rets.append(g)
            rets.reverse()
            adv = [rt - v for rt, v in zip(rets, ep_v, strict=True)]

            states_l.extend(ep_s)
            actions_l.extend(ep_a)
            old_lp_l.extend(ep_lp)
            returns_l.extend(rets)
            adv_l.extend(adv)

        s_t = torch.tensor(np.asarray(states_l, dtype=np.float32))
        a_t = torch.tensor(actions_l, dtype=torch.long)
        old_lp_t = torch.tensor(old_lp_l, dtype=torch.float32)
        ret_t = torch.tensor(returns_l, dtype=torch.float32)
        adv_t = torch.tensor(adv_l, dtype=torch.float32)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-6)

        for _ in range(ppo_epochs):
            logits, vals = net(s_t)
            dist = torch.distributions.Categorical(logits=logits)
            new_lp = dist.log_prob(a_t)
            ratio = torch.exp(new_lp - old_lp_t)
            surr1 = ratio * adv_t
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t
            policy_loss = -torch.min(surr1, surr2).mean()
            value_loss = F.mse_loss(vals, ret_t)
            entropy_bonus = dist.entropy().mean()
            loss = policy_loss + 0.5 * value_loss - 0.015 * entropy_bonus
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()

    net.eval()
    return net


class PPOPolicy:
    """Wrapper exposing a deterministic greedy `.act(state)` interface for a trained PPO Actor-Critic."""

    name = "ppo"

    def __init__(self, net: ActorCriticNet) -> None:
        self.net = net

    def act(self, state: np.ndarray) -> int:
        with torch.no_grad():
            logits, _ = self.net(torch.tensor(state, dtype=torch.float32).unsqueeze(0))
            return int(logits.argmax(dim=-1).item())


__all__ = [
    "ActorCriticNet",
    "DQNAgent",
    "PPOPolicy",
    "PreventiveThresholdPolicy",
    "ReactivePolicy",
    "TabularQAgent",
    "TurbineDigitalTwinEnv",
    "TwinConfig",
    "evaluate_policy",
    "train_ppo",
]
