"""Run ORION Planning Agents, Multimodal Decision Fusion & Digital-Twin RL Benchmark (3 seeds)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from orion.agents import IndustrialPlanningAgent
from orion.kg.builder import build_industrial_kg
from orion.rl import (
    DQNAgent,
    PPOPolicy,
    PreventiveThresholdPolicy,
    ReactivePolicy,
    TabularQAgent,
    TurbineDigitalTwinEnv,
    TwinConfig,
    evaluate_policy,
    train_ppo,
)

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
ASSETS = ROOT.parent / "assets"

C_ACCENT = "#B84A27"
C_SLATE = "#1A434E"
C_GREEN = "#1E7A55"
C_MUTED = "#6C7A89"
C_AMBER = "#D97706"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.edgecolor": "#CBD5E1",
    "axes.grid": True,
    "grid.color": "#E2E8F0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "figure.facecolor": "white",
})


def run_agent_scenarios() -> list[dict]:
    corpus = build_industrial_kg(seed=0, n_incidents_per_fault=30, backend="networkx")
    agent = IndustrialPlanningAgent(corpus.store)
    scenarios = [
        {"name": "Nominal operation", "query": "T30 routine check", "vision_score": 0.12, "rul_cycles": 118.0, "uncertainty_entropy": 0.18},
        {"name": "Early wear watch", "query": "T50 exhaust temperature drift", "vision_score": 0.42, "rul_cycles": 68.0, "uncertainty_entropy": 0.35},
        {"name": "High uncertainty", "query": "vib_rms bearing anomaly", "vision_score": 0.48, "rul_cycles": 74.0, "uncertainty_entropy": 1.48},
        {"name": "Surface defect + RUL", "query": "T30 HPC blade scratch", "vision_score": 0.78, "rul_cycles": 41.0, "uncertainty_entropy": 0.31},
        {"name": "Critical RUL floor", "query": "Ps30 pressure drop", "vision_score": 0.25, "rul_cycles": 12.0, "uncertainty_entropy": 0.22},
        {"name": "Severe multimodal", "query": "T30 HPC Outlet Temperature rise", "vision_score": 0.94, "rul_cycles": 18.0, "uncertainty_entropy": 0.28},
    ]
    results = []
    for sc in scenarios:
        rep = agent.plan(
            query=sc["query"],
            vision_score=sc["vision_score"],
            rul_cycles=sc["rul_cycles"],
            uncertainty_entropy=sc["uncertainty_entropy"],
        )
        results.append({
            "scenario": sc["name"],
            "priority_score": rep.priority_score,
            "urgency_level": rep.urgency_level,
            "recommended_action": rep.recommended_action,
            "escalated": rep.escalated_to_human,
            "procedures_found": len(rep.procedures),
            "causal_paths": len(rep.causal_paths),
            "tool_calls": len(rep.trace),
            "latency_ms": rep.total_latency_ms,
        })
    return results


def run_rl_benchmark(seeds: list[int] | None = None) -> dict:
    seeds = seeds or [0, 1, 2]
    torch.set_num_threads(2)
    cfg = TwinConfig()
    per_policy: dict[str, list[dict]] = {k: [] for k in ("reactive", "threshold", "tabular_q", "double_dqn", "ppo")}

    for s in seeds:
        eval_seed = 9000 + s
        per_policy["reactive"].append(evaluate_policy(ReactivePolicy(), cfg=cfg, n_episodes=50, seed=eval_seed))
        per_policy["threshold"].append(
            evaluate_policy(PreventiveThresholdPolicy(health_threshold=0.22), cfg=cfg, n_episodes=50, seed=eval_seed)
        )

        tab_env = TurbineDigitalTwinEnv(cfg=cfg, seed=s)
        tab = TabularQAgent()
        tab.train(tab_env, episodes=300, seed=s)
        per_policy["tabular_q"].append(evaluate_policy(tab, cfg=cfg, n_episodes=50, seed=eval_seed))

        dqn_env = TurbineDigitalTwinEnv(cfg=cfg, seed=s + 17)
        dqn = DQNAgent()
        dqn.train(dqn_env, episodes=180, seed=s)
        per_policy["double_dqn"].append(evaluate_policy(dqn, cfg=cfg, n_episodes=50, seed=eval_seed))

        ppo_env = TurbineDigitalTwinEnv(cfg=cfg, seed=s + 31)
        ppo_net = train_ppo(ppo_env, episodes=240, seed=s)
        per_policy["ppo"].append(evaluate_policy(PPOPolicy(ppo_net), cfg=cfg, n_episodes=50, seed=eval_seed))

    summary = {}
    for name, runs in per_policy.items():
        summary[name] = {
            "mean_reward": round(float(np.mean([r["mean_reward"] for r in runs])), 2),
            "std_reward": round(float(np.std([r["mean_reward"] for r in runs])), 2),
            "failures_per_ep": round(float(np.mean([r["mean_failures"] for r in runs])), 4),
            "std_failures": round(float(np.std([r["mean_failures"] for r in runs])), 4),
            "maintenances_per_ep": round(float(np.mean([r["mean_maintenances"] for r in runs])), 3),
        }
    return summary


def plot_agents(agent_res: list[dict], out: Path) -> None:
    names = [r["scenario"] for r in agent_res]
    scores = [r["priority_score"] for r in agent_res]
    lat = [r["latency_ms"] for r in agent_res]
    cols = [C_ACCENT if r["escalated"] else C_SLATE for r in agent_res]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=220)
    y = np.arange(len(names))
    b1 = axes[0].barh(y, scores, color=cols, height=0.58)
    axes[0].axvline(0.80, color="#DC2626", linestyle="--", linewidth=1.1, label="CRITICAL cutoff (0.80)")
    axes[0].axvline(0.62, color=C_AMBER, linestyle=":", linewidth=1.1, label="HIGH cutoff (0.62)")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.24)
    axes[0].set_xlabel("Fused Priority Score [0, 1]")
    axes[0].set_title("Multimodal Planning Agent Priority & Escalation")
    axes[0].legend(fontsize=7.8, loc="upper center", bbox_to_anchor=(0.5, -0.20), ncol=2, frameon=True)
    for b, r in zip(b1, agent_res):
        tag = f"{r['priority_score']:.2f} ({'ESC' if r['escalated'] else r['urgency_level']})"
        axes[0].text(r["priority_score"] + 0.02, b.get_y() + b.get_height() / 2, tag, va="center", fontsize=7.8, fontweight="bold")

    axes[1].barh(y, lat, color=C_GREEN, height=0.55)
    axes[1].set_yticks(y)
    axes[1].set_yticklabels([f"{r['tool_calls']} tools" for r in agent_res], fontsize=8.5)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("End-to-End Plan Latency (ms on CPU)")
    axes[1].set_title("State-Graph Tool Execution Latency")
    for i, v in enumerate(lat):
        axes[1].text(v + 0.2, i, f"{v:.1f} ms", va="center", fontsize=8, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def plot_rl(rl_sum: dict, out: Path) -> None:
    policies = ["reactive", "tabular_q", "ppo", "double_dqn", "threshold"]
    labels = ["Reactive\nBaseline", "Tabular\nQ-Learn", "PPO\n(Actor-Critic)", "Double-DQN\n(Scaled)", "Threshold\nOracle"]
    rewards = [rl_sum[p]["mean_reward"] for p in policies]
    r_err = [rl_sum[p]["std_reward"] for p in policies]
    fails = [rl_sum[p]["failures_per_ep"] for p in policies]
    cols = [C_MUTED, C_AMBER, C_SLATE, C_ACCENT, C_GREEN]

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0), dpi=220)
    x = np.arange(len(policies))
    b1 = axes[0].bar(x, rewards, yerr=r_err, capsize=4, color=cols, width=0.56)
    axes[0].set_ylim(0, 240)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, fontsize=8.3)
    axes[0].set_ylabel("Mean Episode Reward (higher is better)")
    axes[0].set_title("Digital-Twin RL Policies (3 seeds x 50 episodes)")
    for b, v, e in zip(b1, rewards, r_err):
        axes[0].text(b.get_x() + b.get_width() / 2, v + e + 5, f"{v:.1f}", ha="center", fontsize=8.5, fontweight="bold")

    b2 = axes[1].bar(x, fails, color=cols, width=0.56)
    axes[1].set_ylim(0, 2.35)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, fontsize=8.3)
    axes[1].set_ylabel("Unplanned Failures per Episode (lower is better)")
    axes[1].set_title("Breakdown Reduction in Digital-Twin Simulation")
    for b, v in zip(b2, fails):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 0.05, f"{v:.3f}", ha="center", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(out, dpi=220)
    plt.close(fig)


def main() -> None:
    agent_res = run_agent_scenarios()
    rl_sum = run_rl_benchmark([0, 1, 2])

    plot_agents(agent_res, DOCS / "orion_agents_benchmark.png")
    plot_rl(rl_sum, DOCS / "orion_rl_digital_twin.png")
    ASSETS.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DOCS / "orion_agents_benchmark.png", ASSETS / "orion_agents_benchmark.png")
    shutil.copy2(DOCS / "orion_rl_digital_twin.png", ASSETS / "orion_rl_digital_twin.png")

    payload = {"agent_scenarios": agent_res, "rl_digital_twin_3seeds": rl_sum}
    (DOCS / "results_agents_rl.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# ORION — Planning Agents, Decision Fusion and Digital-Twin RL\n",
        "Generated by `scripts/run_agents_rl.py` (3 seeds, 50 held-out simulation episodes per seed).\n",
        "## 1. Multimodal Planning Agent Scenarios\n",
        "| Scenario | Priority | Urgency | Action | Escalated | SOPs | Latency (ms) |",
        "|---|---:|---|---|---|---:|---:|",
    ]
    for r in agent_res:
        lines.append(
            f"| {r['scenario']} | {r['priority_score']:.2f} | {r['urgency_level']} | "
            f"`{r['recommended_action']}` | {r['escalated']} | {r['procedures_found']} | {r['latency_ms']:.1f} |"
        )
    lines.extend([
        "\n![Planning Agent Benchmark](orion_agents_benchmark.png)\n",
        "## 2. Digital-Twin RL Policy Comparison (3 seeds x 50 episodes)\n",
        "| Policy | Mean Reward | Failures / ep | Maintenances / ep |",
        "|---|---:|---:|---:|",
    ])
    for p in ("reactive", "tabular_q", "ppo", "double_dqn", "threshold"):
        d = rl_sum[p]
        lines.append(
            f"| `{p}` | {d['mean_reward']:.1f} ± {d['std_reward']:.1f} | "
            f"{d['failures_per_ep']:.3f} ± {d['std_failures']:.3f} | {d['maintenances_per_ep']:.2f} |"
        )
    lines.append("\n![Digital-Twin RL Comparison](orion_rl_digital_twin.png)\n")
    (DOCS / "agents_rl_planning.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(rl_sum, indent=2))


if __name__ == "__main__":
    main()
