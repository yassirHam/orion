"""Run ORION Month 2 — PyTorch Geometric GNN benchmark (MLP vs GCN vs GraphSAGE vs GAT)."""
from __future__ import annotations

import argparse

from orion.experiment import aggregate, base_manifest, create_run_dir, load_config, markdown_table, write_json
from orion.gnn.dataset import build_pyg_dataset
from orion.gnn.train import train_gnn_experiment
from orion.kg.builder import build_industrial_kg
from orion.reproducibility import Timer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/m2_gnn.yaml")
    parser.add_argument("--backend", choices=["networkx", "neo4j"], default=None)
    parser.add_argument("--mask-incident-text", action="store_true", help="Ablation: mask incident text to telemetry-only so models must rely on KG edges.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.backend:
        cfg["kg"]["backend"] = args.backend
    if args.mask_incident_text:
        cfg.setdefault("dataset", {})["mask_incident_text"] = True
        cfg["experiment"] = cfg.get("experiment", "m2_gnn_pyg") + "_struct_only"
    run_dir = create_run_dir(cfg)
    manifest = base_manifest(cfg)

    models = cfg.get("models", ["mlp", "gcn", "graphsage", "gat"])
    per_arch: dict[str, list[dict]] = {m: [] for m in models}
    tr = cfg.get("train", {})
    ds_cfg = cfg.get("dataset", {})

    with Timer("m2_gnn") as t:
        for seed in cfg.get("seeds", [0, 1, 2]):
            corpus = build_industrial_kg(
                seed=seed,
                n_incidents_per_fault=cfg["kg"].get("n_incidents_per_fault", 30),
                backend=cfg["kg"].get("backend", "networkx"),
            )
            bundle = build_pyg_dataset(
                corpus.store,
                fault_classes=corpus.fault_modes,
                seed=seed,
                train_ratio=ds_cfg.get("train_ratio", 0.60),
                val_ratio=ds_cfg.get("val_ratio", 0.20),
                text_dim=ds_cfg.get("text_dim", 24),
                mask_incident_text=ds_cfg.get("mask_incident_text", False),
            )
            for arch in models:
                _, metrics, _ = train_gnn_experiment(
                    arch=arch,
                    bundle=bundle,
                    seed=seed,
                    hidden_dim=tr.get("hidden_dim", 64),
                    emb_dim=tr.get("emb_dim", 64),
                    dropout=tr.get("dropout", 0.2),
                    lr=tr.get("lr", 0.01),
                    weight_decay=tr.get("weight_decay", 5e-4),
                    epochs=tr.get("epochs", 120),
                    patience=tr.get("patience", 25),
                    lp_weight=tr.get("lp_weight", 0.5),
                )
                per_arch[arch].append(metrics)
            corpus.store.close()

    keys = [
        "test_accuracy",
        "test_macro_f1",
        "test_auroc",
        "test_lp_auroc",
        "test_lp_ap",
        "test_entropy",
        "params",
    ]
    summary = aggregate(per_arch, keys)
    manifest["elapsed_seconds"] = t.seconds
    write_json(run_dir / "manifest.json", manifest)
    write_json(run_dir / "per_arch_seeds.json", per_arch)
    write_json(run_dir / "summary.json", summary)

    table = markdown_table(
        summary,
        keys=keys,
        labels=["Test Acc", "Macro-F1", "NC AUROC", "LP AUROC", "LP AP", "MC Entropy", "Params"],
        pct=True,
        raw_keys={"params", "test_entropy"},
        index_name="model",
    )
    md = f"# Month 2 — PyTorch Geometric GNN Benchmark\n\n{table}\n"
    (run_dir / "summary.md").write_text(md, encoding="utf-8")
    print(f"Saved Month 2 GNN run to {run_dir}")
    print(table)


if __name__ == "__main__":
    main()
