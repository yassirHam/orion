"""Run ORION Month 4 — Jalal's Rotations (Vision Encoder + Digital-Twin RL Policy)."""
from __future__ import annotations

import argparse
from pathlib import Path

from orion.experiment import aggregate, base_manifest, create_run_dir, load_config, markdown_table, write_json
from orion.reproducibility import Timer
from orion.rotations.rl_maintenance import run_rl_rotation
from orion.rotations.vision_encoder import train_vision_encoder_rotation
from orion.synth_data import generate as generate_synth_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/m4_rotations_jalal.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_dir = create_run_dir(cfg)
    manifest = base_manifest(cfg)

    v_cfg = cfg.get("vision", {})
    rl_cfg = cfg.get("rl", {})
    data_root = Path(v_cfg.get("data_root", "data"))
    category = v_cfg.get("category", "synthetic_widget")
    if not (data_root / category / "train" / "good").exists():
        generate_synth_dataset(
            root=str(data_root),
            category=category,
            size=v_cfg.get("image_size", 64),
            seed=42,
            counts={"train_good": 120, "test_good": 60, "test_spot": 40, "test_scratch": 40},
        )

    vis_runs: dict[str, list[dict]] = {"vision_encoder": []}
    rl_runs: dict[str, list[dict]] = {"reactive": [], "threshold": [], "tabular_q": [], "dqn": []}

    with Timer("m4_rotations_jalal") as t:
        for seed in cfg.get("seeds", [0, 1, 2]):
            _, vm = train_vision_encoder_rotation(
                data_root=data_root,
                category=category,
                seed=seed,
                image_size=v_cfg.get("image_size", 64),
                epochs=v_cfg.get("epochs", 10),
                batch_size=v_cfg.get("batch_size", 32),
                lr=v_cfg.get("lr", 1e-3),
                emb_dim=v_cfg.get("emb_dim", 64),
                supcon_weight=v_cfg.get("supcon_weight", 0.5),
            )
            vis_runs["vision_encoder"].append(vm)

            rl_res = run_rl_rotation(
                seed=seed,
                tabular_episodes=rl_cfg.get("tabular_episodes", 300),
                dqn_episodes=rl_cfg.get("dqn_episodes", 160),
                eval_episodes=rl_cfg.get("eval_episodes", 50),
            )
            for pol, metrics in rl_res.items():
                rl_runs[pol].append(metrics)

    vis_summary = aggregate(vis_runs, ["test_auroc", "test_f1", "emb_proto_auroc", "val_auroc"])
    rl_summary = aggregate(rl_runs, ["mean_reward", "mean_failures", "mean_maintenances"])

    # Combine into a portable summary.json compatible with scripts/evaluate_run.py
    combined_summary = {
        "vision_encoder": vis_summary["vision_encoder"],
        **{f"rl_{k}": rl_summary[k] for k in ("reactive", "threshold", "tabular_q", "dqn")},
        "mean": {
            "vision_test_auroc": vis_summary["vision_encoder"]["test_auroc"],
            "vision_test_f1": vis_summary["vision_encoder"]["test_f1"],
            "vision_emb_proto_auroc": vis_summary["vision_encoder"]["emb_proto_auroc"],
            "rl_dqn_reward": rl_summary["dqn"]["mean_reward"],
            "rl_dqn_failures": rl_summary["dqn"]["mean_failures"],
            "rl_tabular_q_reward": rl_summary["tabular_q"]["mean_reward"],
            "rl_reactive_reward": rl_summary["reactive"]["mean_reward"],
        },
    }

    manifest["elapsed_seconds"] = t.seconds
    write_json(run_dir / "manifest.json", manifest)
    write_json(run_dir / "summary.json", combined_summary)
    write_json(run_dir / "vision_summary.json", vis_summary)
    write_json(run_dir / "rl_summary.json", rl_summary)

    vis_tbl = markdown_table(
        {"vision_encoder": vis_summary["vision_encoder"]},
        keys=["val_auroc", "test_auroc", "test_f1", "emb_proto_auroc"],
        labels=["Val AUROC", "Test AUROC", "Test F1", "Proto AUROC"],
        pct=True,
        index_name="model",
    )
    rl_tbl = markdown_table(
        {k: rl_summary[k] for k in ("reactive", "threshold", "tabular_q", "dqn")},
        keys=["mean_reward", "mean_failures", "mean_maintenances"],
        labels=["Mean Reward", "Failures/ep", "Maintenances/ep"],
        pct=False,
        index_name="policy",
    )
    md = (
        "# Month 4 — Jalal's Rotations (Vision Encoder & Digital-Twin RL)\n\n"
        f"## Rotation 1: Supervised-Contrastive Vision Encoder\n\n{vis_tbl}\n\n"
        f"## Rotation 2: Predictive Maintenance RL (Digital Twin Simulation)\n\n{rl_tbl}\n"
    )
    (run_dir / "summary.md").write_text(md, encoding="utf-8")
    print(f"Saved Month 4 Rotations run to {run_dir}")
    print(vis_tbl)
    print()
    print(rl_tbl)


if __name__ == "__main__":
    main()
