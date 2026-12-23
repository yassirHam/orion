"""Generate unified Jalal ORION research report + presentation-ready figures.

Mirrors ``scripts/report_m1.py`` and ``scripts/report_rul.py``: reads the latest
completed run folders for M1 KG+Retrieval, M2 GNN (full & telemetry-only),
M2 Graph RAG, M3 Retrieval Fusion, and M4 Rotations, then writes:
- ``docs/results_jalal.md``
- ``docs/results_jalal.json``
- ``docs/jalal_gnn_ablation.png``
- ``docs/jalal_retrieval_fusion.png``
- ``docs/jalal_rotations.png``
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from orion.experiment import markdown_table, write_json


def _latest_run(runs_dir: Path, pattern: str) -> Path:
    matches = sorted(
        p for p in runs_dir.glob(pattern)
        if p.is_dir() and (p / "summary.json").exists() and (p / "manifest.json").exists()
    )
    if not matches:
        raise FileNotFoundError(f"No completed run matching '{pattern}' in {runs_dir}")
    return matches[-1]


def _load(run_dir: Path, filename: str) -> dict:
    return json.loads((run_dir / filename).read_text(encoding="utf-8"))


def _plot_gnn_ablation(full_sum: dict, struct_sum: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = ["mlp", "gcn", "graphsage", "rgcn", "gat"]
    labels = ["MLP\n(no graph)", "GCN", "GraphSAGE", "R-GCN\n(typed)", "GAT\n(4 heads)"]
    x = np.arange(len(models))
    w = 0.35

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))
    panels = [
        ("Fault-Mode Diagnosis (Test Accuracy %)", "test_accuracy"),
        ("SOP Link Prediction (Test AUROC %)", "test_lp_auroc"),
    ]
    for ax, (title, key) in zip(axes, panels):
        f_vals = [100 * full_sum[m][key]["mean"] for m in models]
        f_errs = [100 * full_sum[m][key]["std"] for m in models]
        s_vals = [100 * struct_sum[m][key]["mean"] for m in models]
        s_errs = [100 * struct_sum[m][key]["std"] for m in models]

        b1 = ax.bar(x - w / 2, f_vals, w, yerr=f_errs, capsize=3, label="Full features (text + telemetry + KG)", color="#2E5B88")
        b2 = ax.bar(x + w / 2, s_vals, w, yerr=s_errs, capsize=3, label="Telemetry-only (KG structure required)", color="#E07A38")
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(0, 118)
        ax.set_ylabel("Score (%)", fontsize=9)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        for bars, errs in ((b1, f_errs), (b2, s_errs)):
            for bar, err in zip(bars, errs):
                h = bar.get_height()
                txt = "100" if h >= 99.95 else f"{h:.1f}"
                ax.annotate(txt, (bar.get_x() + bar.get_width() / 2, h + err + 2.0),
                            ha="center", va="bottom", fontsize=7.5)
    axes[0].legend(loc="lower right", fontsize=8, framealpha=0.95)
    fig.suptitle("ORION Month 2 — PyTorch Geometric GNN vs Feature-Only MLP (3 seeds)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_retrieval_and_graphrag(fusion_sum: dict, graphrag_sum: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))

    # Panel 1: Month 3 Retrieval Fusion
    methods = ["bm25", "dense", "kg_ppr", "gnn", "naive_avg", "rrf", "calibrated_z_mean", "calibrated_z_weighted"]
    m_labels = ["BM25", "Dense", "KG-PPR", "GNN", "Naive\nAvg", "RRF\n(k=60)", "Calib\nz-mean", "Calib\nz-wgt"]
    x = np.arange(len(methods))
    w = 0.36
    ndcg = [100 * fusion_sum[m]["ndcg@5"]["mean"] for m in methods]
    mp = [100 * fusion_sum[m]["map"]["mean"] for m in methods]
    axes[0].bar(x - w / 2, ndcg, w, label="nDCG@5 (%)", color="#2E5B88")
    axes[0].bar(x + w / 2, mp, w, label="MAP (%)", color="#3D9970")
    axes[0].set_title("Month 3 — Retrieval Fusion (Held-Out Test Queries)", fontsize=10, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(m_labels, fontsize=8)
    axes[0].set_ylim(90, 100)
    axes[0].set_ylabel("Score (%)", fontsize=9)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8)

    # Panel 2: Month 2 Graph RAG Ablation
    modes = ["dense_rag", "kg_only", "graphrag", "graphrag_gnn"]
    g_labels = ["Dense RAG", "KG Only", "Graph RAG", "Graph RAG\n+ GNN"]
    gx = np.arange(len(modes))
    pc = [100 * graphrag_sum[m]["path_coverage"]["mean"] for m in modes]
    fa = [100 * graphrag_sum[m]["fault_acc"]["mean"] for m in modes]
    ff = [100 * graphrag_sum[m]["faithfulness"]["mean"] for m in modes]
    w2 = 0.25
    axes[1].bar(gx - w2, pc, w2, label="Causal Path Coverage (%)", color="#E07A38")
    axes[1].bar(gx, fa, w2, label="Fault / SOP Accuracy (%)", color="#2E5B88")
    axes[1].bar(gx + w2, ff, w2, label="Citation Faithfulness (%)", color="#3D9970")
    axes[1].set_title("Month 2 — Grounded Graph RAG Ablation", fontsize=10, fontweight="bold")
    axes[1].set_xticks(gx)
    axes[1].set_xticklabels(g_labels, fontsize=8.5)
    axes[1].set_ylim(90, 103.5)
    axes[1].set_ylabel("Score (%)", fontsize=9)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=7.8, loc="upper center", ncol=2, framealpha=0.95)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_rotations(rot_sum: dict, out_path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

    # Panel 1: RL Maintenance Policies (Digital Twin)
    pols = ["rl_reactive", "rl_dqn", "rl_tabular_q", "rl_threshold"]
    p_labels = ["Reactive\n(baseline)", "Double-DQN\n(RL)", "Tabular-Q\n(RL)", "Threshold\n(heuristic)"]
    rewards = [rot_sum[p]["mean_reward"]["mean"] for p in pols]
    r_errs = [rot_sum[p]["mean_reward"]["std"] for p in pols]
    fails = [rot_sum[p]["mean_failures"]["mean"] for p in pols]
    x = np.arange(len(pols))
    colors = ["#B03A2E", "#E07A38", "#2E5B88", "#3D9970"]
    bars = axes[0].bar(x, rewards, yerr=r_errs, capsize=4, color=colors)
    axes[0].set_title("Rotation 2 — Digital-Twin RL Maintenance", fontsize=10, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(p_labels, fontsize=8.5)
    axes[0].set_ylabel("Mean Episode Reward", fontsize=9)
    axes[0].set_ylim(0, 260)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, err, f in zip(bars, r_errs, fails):
        h = bar.get_height()
        axes[0].annotate(f"R={h:.0f}\n({f:.2f} fail/ep)", (bar.get_x() + bar.get_width() / 2, h + err + 6),
                         ha="center", va="bottom", fontsize=7.5)

    # Panel 2: Vision Encoder Rotation
    v = rot_sum["vision_encoder"]
    v_keys = ["val_auroc", "test_auroc", "test_f1", "emb_proto_auroc"]
    v_labels = ["Val AUROC", "Test AUROC", "Test F1", "Normal-Proto\nAUROC"]
    v_vals = [100 * v[k]["mean"] for k in v_keys]
    v_errs = [100 * v[k]["std"] for k in v_keys]
    vx = np.arange(len(v_keys))
    vbars = axes[1].bar(vx, v_vals, yerr=v_errs, capsize=4, color="#2E5B88")
    axes[1].set_title("Rotation 1 — SupCon Vision Encoder", fontsize=10, fontweight="bold")
    axes[1].set_xticks(vx)
    axes[1].set_xticklabels(v_labels, fontsize=8.5)
    axes[1].set_ylim(70, 112)
    axes[1].set_ylabel("Score (%)", fontsize=9)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)
    for bar, err in zip(vbars, v_errs):
        h = bar.get_height()
        axes[1].annotate(f"{h:.1f}%", (bar.get_x() + bar.get_width() / 2, h + err + 1.5),
                         ha="center", va="bottom", fontsize=8)

    fig.suptitle("ORION Month 4 — Jalal's Cross-Axis Rotations (3 seeds)", fontsize=11, fontweight="bold")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", type=Path, default=Path("runs"))
    ap.add_argument("--out", type=Path, default=Path("docs/results_jalal.md"))
    args = ap.parse_args()

    r_m1 = _latest_run(args.runs_dir, "*_m1_kg_retrieval_*")
    r_gnn_full = _latest_run(args.runs_dir, "*_m2_gnn_pyg_[0-9a-f]*")
    r_gnn_struct = _latest_run(args.runs_dir, "*_m2_gnn_pyg_struct_only_*")
    r_graphrag = _latest_run(args.runs_dir, "*_m2_graphrag_*")
    r_fusion = _latest_run(args.runs_dir, "*_m3_retrieval_fusion_*")
    r_rot = _latest_run(args.runs_dir, "*_m4_rotations_jalal_*")

    m1_sum = _load(r_m1, "summary.json")
    gnn_full_sum = _load(r_gnn_full, "summary.json")
    gnn_struct_sum = _load(r_gnn_struct, "summary.json")
    graphrag_sum = _load(r_graphrag, "summary.json")
    fusion_sum = _load(r_fusion, "summary.json")
    rot_sum = _load(r_rot, "summary.json")

    _plot_gnn_ablation(gnn_full_sum, gnn_struct_sum, args.out.with_name("jalal_gnn_ablation.png"))
    _plot_retrieval_and_graphrag(fusion_sum, graphrag_sum, args.out.with_name("jalal_retrieval_fusion.png"))
    _plot_rotations(rot_sum, args.out.with_name("jalal_rotations.png"))

    consolidated = {
        "runs": {
            "m1_kg_retrieval": r_m1.name,
            "m2_gnn_full": r_gnn_full.name,
            "m2_gnn_struct_only": r_gnn_struct.name,
            "m2_graphrag": r_graphrag.name,
            "m3_retrieval_fusion": r_fusion.name,
            "m4_rotations_jalal": r_rot.name,
        },
        "m1_kg_retrieval": m1_sum,
        "m2_gnn_full": gnn_full_sum,
        "m2_gnn_struct_only": gnn_struct_sum,
        "m2_graphrag": graphrag_sum,
        "m3_retrieval_fusion": fusion_sum,
        "m4_rotations_jalal": rot_sum,
    }
    write_json(args.out.with_suffix(".json"), consolidated)

    lines = [
        "# ORION — Jalal Grini Consolidated Results (generated by scripts/report_jalal.py)\n",
        "Runs:",
        f"- M1 KG + Retrieval: `{r_m1.name}`",
        f"- M2 PyG GNN (full): `{r_gnn_full.name}`",
        f"- M2 PyG GNN (telemetry-only): `{r_gnn_struct.name}`",
        f"- M2 Graph RAG: `{r_graphrag.name}`",
        f"- M3 Retrieval Fusion: `{r_fusion.name}`",
        f"- M4 Rotations: `{r_rot.name}`\n",
        "## Month 1 — Knowledge Graph & Retrieval\n",
        markdown_table(m1_sum, ["mrr", "map", "ndcg@5", "recall@5", "hit@5"],
                       ["MRR", "MAP", "nDCG@5", "Recall@5", "Hit@5"], pct=True, index_name="retriever"),
        "\n## Month 2 — PyTorch Geometric GNN (Telemetry-Only Structure Ablation)\n",
        markdown_table(gnn_struct_sum, ["test_accuracy", "test_macro_f1", "test_auroc", "test_lp_auroc", "test_lp_ap"],
                       ["Test Acc", "Macro-F1", "NC AUROC", "LP AUROC", "LP AP"], pct=True, index_name="model"),
        "\n![GNN Ablation](jalal_gnn_ablation.png)\n",
        "## Month 2 — Grounded Graph RAG & Month 3 — Retrieval Fusion\n",
        markdown_table(graphrag_sum, ["ndcg@5", "recall@5", "fault_acc", "procedure_acc", "path_coverage", "faithfulness"],
                       ["nDCG@5", "Recall@5", "Fault Acc", "SOP Acc", "Path Cov", "Faithful"], pct=True, index_name="mode"),
        "\n",
        markdown_table(fusion_sum, ["mrr", "map", "ndcg@5", "recall@5", "hit@5"],
                       ["MRR", "MAP", "nDCG@5", "Recall@5", "Hit@5"], pct=True, index_name="method"),
        "\n![Retrieval Fusion and Graph RAG](jalal_retrieval_fusion.png)\n",
        "## Month 4 — Cross-Axis Rotations (Vision Encoder & Digital-Twin RL)\n",
        markdown_table(
            {k: rot_sum[k] for k in ("rl_reactive", "rl_threshold", "rl_tabular_q", "rl_dqn")},
            ["mean_reward", "mean_failures", "mean_maintenances"],
            ["Mean Reward", "Failures/ep", "Maintenances/ep"],
            pct=False,
            index_name="policy",
        ),
        "\n![Rotations](jalal_rotations.png)\n",
    ]
    args.out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {args.out}, {args.out.with_suffix('.json')}, and 3 PNG figures.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
