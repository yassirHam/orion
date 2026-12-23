"""Run ORION Real-Data Benchmark for Jalal:
1. Real NASA C-MAPSS (FD001 & FD003) -> Knowledge Graph (NetworkX / live Neo4j) + PyG GNN (MLP vs GCN vs GraphSAGE vs R-GCN vs GAT)
2. Real MVTec AD (bottle & screw) -> Jalal's SupCon Vision Encoder Rotation
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from orion.experiment import aggregate, base_manifest, create_run_dir, load_config, markdown_table, write_json
from orion.gnn.train import train_gnn_experiment
from orion.kg.cmapss_kg import build_real_cmapss_kg_and_pyg
from orion.reproducibility import Timer
from orion.rotations.vision_encoder import train_vision_encoder_rotation


def _plot_real_results(gnn_by_subset: dict, mvtec_sum: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = ["mlp", "gcn", "graphsage", "rgcn", "gat"]
    m_labels = ["MLP\n(no graph)", "GCN", "GraphSAGE", "R-GCN\n(typed)", "GAT\n(4 heads)"]
    subsets = sorted(gnn_by_subset.keys())

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.5))
    x = np.arange(len(models))
    n_sub = len(subsets)
    w = 0.76 / max(n_sub, 1)
    palette = ["#2E5B88", "#5B8EC1", "#E07A38", "#3D9970"]

    # Panel 1: Real NASA C-MAPSS Health-Stage Classification (Macro-F1 %)
    for idx, sub in enumerate(subsets):
        vals = [100 * gnn_by_subset[sub][m]["test_macro_f1"]["mean"] for m in models]
        errs = [100 * gnn_by_subset[sub][m]["test_macro_f1"]["std"] for m in models]
        offset = (idx - (n_sub - 1) / 2) * w
        axes[0].bar(x + offset, vals, w, yerr=errs, capsize=2, label=sub, color=palette[idx % len(palette)])
    axes[0].set_title(f"Real NASA C-MAPSS ({n_sub} Subsets) — Macro-F1 (%)", fontsize=9.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(m_labels, fontsize=8)
    axes[0].set_ylim(55, 102)
    axes[0].set_ylabel("Macro-F1 (%)", fontsize=9)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=7.5, ncol=2, loc="lower right", framealpha=0.95)

    # Panel 2: Real NASA C-MAPSS Cross-Entity SOP Link Prediction (LP AUROC %)
    for idx, sub in enumerate(subsets):
        vals = [100 * gnn_by_subset[sub][m]["test_lp_auroc"]["mean"] for m in models]
        errs = [100 * gnn_by_subset[sub][m]["test_lp_auroc"]["std"] for m in models]
        offset = (idx - (n_sub - 1) / 2) * w
        axes[1].bar(x + offset, vals, w, yerr=errs, capsize=2, label=sub, color=palette[idx % len(palette)])
    axes[1].set_title(f"Real C-MAPSS ({n_sub} Subsets) — Engine->SOP LP AUROC (%)", fontsize=9.5, fontweight="bold")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(m_labels, fontsize=8)
    axes[1].set_ylim(35, 105)
    axes[1].set_ylabel("AUROC (%)", fontsize=9)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=7.5, ncol=2, loc="lower right", framealpha=0.95)

    # Panel 3: Real MVTec AD Vision Encoder Rotation (Test AUROC, Test F1 & kNN Normal-Bank AUROC)
    cats = [c for c in mvtec_sum if c != "mean"]
    cx = np.arange(len(cats))
    w3 = 0.25
    t_auc = [100 * mvtec_sum[c]["test_auroc"]["mean"] for c in cats]
    t_err = [100 * mvtec_sum[c]["test_auroc"]["std"] for c in cats]
    t_f1 = [100 * mvtec_sum[c]["test_f1"]["mean"] for c in cats]
    f1_err = [100 * mvtec_sum[c]["test_f1"]["std"] for c in cats]
    p_auc = [100 * mvtec_sum[c]["emb_proto_auroc"]["mean"] for c in cats]
    p_err = [100 * mvtec_sum[c]["emb_proto_auroc"]["std"] for c in cats]
    b1 = axes[2].bar(cx - w3, t_auc, w3, yerr=t_err, capsize=3, label="Test AUROC (%)", color="#2E5B88")
    b2 = axes[2].bar(cx, t_f1, w3, yerr=f1_err, capsize=3, label="Test F1 (%)", color="#3D9970")
    b3 = axes[2].bar(cx + w3, p_auc, w3, yerr=p_err, capsize=3, label="kNN Normal AUROC (%)", color="#E07A38")
    for bars, errs in ((b1, t_err), (b2, f1_err), (b3, p_err)):
        for bar, err in zip(bars, errs):
            h = bar.get_height()
            axes[2].annotate(f"{h:.1f}", (bar.get_x() + bar.get_width() / 2, h + err + 1.2),
                             ha="center", va="bottom", fontsize=7.5)
    axes[2].set_title("Real MVTec AD — SupCon Vision Encoder", fontsize=9.5, fontweight="bold")
    axes[2].set_xticks(cx)
    axes[2].set_xticklabels(cats, fontsize=9)
    axes[2].set_ylim(50, 114)
    axes[2].set_ylabel("Score (%)", fontsize=9)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)
    axes[2].legend(fontsize=7.5, loc="lower right", framealpha=0.95)

    fig.suptitle("ORION Real-Data Benchmark — NASA C-MAPSS (FD001–FD004, 707 Test Engines) & MVTec AD (3 seeds)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/real_benchmark_jalal.yaml")
    ap.add_argument("--backend", choices=["networkx", "neo4j"], default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    if args.backend:
        cfg["cmapss"]["backend"] = args.backend
    run_dir = create_run_dir(cfg)
    manifest = base_manifest(cfg)

    c_cfg = cfg["cmapss"]
    m_cfg = cfg["mvtec"]
    seeds = cfg.get("seeds", [0, 1, 2])
    models = c_cfg.get("models", ["mlp", "gcn", "graphsage", "rgcn", "gat"])

    gnn_summary_by_subset: dict[str, dict] = {}
    gnn_all_records: dict[str, list[dict]] = {m: [] for m in models}
    kg_stats_by_subset: dict[str, dict] = {}

    with Timer("real_data_benchmark_jalal") as t:
        # 1. Real NASA C-MAPSS KG + PyG GNN
        for subset in c_cfg.get("subsets", ["FD001", "FD003"]):
            per_arch: dict[str, list[dict]] = {m: [] for m in models}
            for seed in seeds:
                # Use live Neo4j on seed 0 if requested, NetworkX for remaining seeds for speed
                be = c_cfg.get("backend", "networkx") if seed == seeds[0] else "networkx"
                real_bundle = build_real_cmapss_kg_and_pyg(
                    root=c_cfg.get("root", "data/cmapss"),
                    subset=subset,
                    window=c_cfg.get("window", 30),
                    knn_k=c_cfg.get("knn_k", 6),
                    seed=seed,
                    backend=be,
                )
                if seed == seeds[0]:
                    kg_stats_by_subset[subset] = real_bundle.store.stats()
                for arch in models:
                    _, metrics, _ = train_gnn_experiment(
                        arch=arch,
                        bundle=real_bundle.pyg_bundle,
                        seed=seed,
                        hidden_dim=c_cfg.get("hidden_dim", 64),
                        emb_dim=c_cfg.get("emb_dim", 64),
                        lr=c_cfg.get("lr", 0.005),
                        epochs=c_cfg.get("epochs", 140),
                        patience=c_cfg.get("patience", 30),
                    )
                    per_arch[arch].append(metrics)
                    gnn_all_records[arch].append(metrics)
                real_bundle.store.close()
            gnn_summary_by_subset[subset] = aggregate(
                per_arch, ["test_accuracy", "test_macro_f1", "test_auroc", "test_lp_auroc", "test_entropy"]
            )

        gnn_overall = aggregate(
            gnn_all_records, ["test_accuracy", "test_macro_f1", "test_auroc", "test_lp_auroc", "test_entropy"]
        )

        # 2. Real MVTec AD Vision Encoder Rotation
        mvtec_per_cat: dict[str, list[dict]] = {}
        mvtec_root = Path(m_cfg.get("root", "data/mvtec"))
        for cat in m_cfg.get("categories", ["bottle", "screw"]):
            if not (mvtec_root / cat / "train" / "good").exists():
                continue
            mvtec_per_cat[cat] = []
            for seed in seeds:
                _, vm = train_vision_encoder_rotation(
                    data_root=mvtec_root,
                    category=cat,
                    seed=seed,
                    image_size=m_cfg.get("image_size", 96),
                    epochs=m_cfg.get("epochs", 15),
                    batch_size=m_cfg.get("batch_size", 24),
                    lr=m_cfg.get("lr", 0.001),
                    emb_dim=m_cfg.get("emb_dim", 64),
                    supcon_weight=m_cfg.get("supcon_weight", 0.5),
                )
                mvtec_per_cat[cat].append(vm)

        mvtec_summary = aggregate(
            mvtec_per_cat, ["val_auroc", "test_auroc", "test_f1", "emb_proto_auroc"]
        ) if mvtec_per_cat else {}

    # Combined portable summary.json compatible with scripts/evaluate_run.py
    gnn_only = [m for m in models if m != "mlp"] or models
    best_gnn = max(gnn_only, key=lambda m: gnn_overall[m]["test_lp_auroc"]["mean"])
    combined = {
        "cmapss_by_subset": gnn_summary_by_subset,
        "cmapss_overall": gnn_overall,
        "mvtec": mvtec_summary,
        "mean": {
            "cmapss_best_gnn_macro_f1": gnn_overall[best_gnn]["test_macro_f1"],
            "cmapss_best_gnn_auroc": gnn_overall[best_gnn]["test_auroc"],
            "cmapss_best_gnn_lp_auroc": gnn_overall[best_gnn]["test_lp_auroc"],
            "cmapss_mlp_macro_f1": gnn_overall["mlp"]["test_macro_f1"],
            **(
                {
                    "mvtec_test_auroc": mvtec_summary["mean"]["test_auroc"],
                    "mvtec_test_f1": mvtec_summary["mean"]["test_f1"],
                    "mvtec_proto_auroc": mvtec_summary["mean"]["emb_proto_auroc"],
                }
                if mvtec_summary
                else {}
            ),
        },
    }

    manifest["elapsed_seconds"] = t.seconds
    manifest["kg_stats"] = kg_stats_by_subset
    manifest["best_gnn_arch"] = best_gnn
    write_json(run_dir / "manifest.json", manifest)
    write_json(run_dir / "summary.json", combined)

    if mvtec_summary:
        _plot_real_results(gnn_summary_by_subset, mvtec_summary, Path("docs/jalal_real_data.png"))

    lines = [f"# Real-Data Benchmark — NASA C-MAPSS & MVTec AD\n"]
    for sub, sm in gnn_summary_by_subset.items():
        lines.append(f"## NASA C-MAPSS {sub} (Real Official Test Engines, 3 seeds)\n")
        lines.append(
            markdown_table(
                sm,
                ["test_accuracy", "test_macro_f1", "test_auroc", "test_lp_auroc", "test_entropy"],
                ["Test Acc", "Macro-F1", "NC AUROC", "LP AUROC", "MC Entropy"],
                pct=True,
                raw_keys={"test_entropy"},
                index_name="model",
            )
        )
        lines.append("")
    if mvtec_summary:
        lines.append("## Real MVTec AD — SupCon Vision Encoder Rotation (3 seeds)\n")
        lines.append(
            markdown_table(
                mvtec_summary,
                ["val_auroc", "test_auroc", "test_f1", "emb_proto_auroc"],
                ["Val AUROC", "Test AUROC", "Test F1", "Proto AUROC"],
                pct=True,
                index_name="category",
            )
        )
    md = "\n".join(lines) + "\n"
    (run_dir / "summary.md").write_text(md, encoding="utf-8")
    print(f"Saved Real-Data Benchmark run to {run_dir}")
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
