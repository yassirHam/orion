"""Run ORION Month 2 — Graph RAG Ablation (Dense RAG vs KG-only vs Graph RAG + GNN)."""
from __future__ import annotations

import argparse

from orion.experiment import aggregate, base_manifest, create_run_dir, load_config, markdown_table, write_json
from orion.gnn.dataset import build_pyg_dataset
from orion.gnn.train import train_gnn_experiment
from orion.graphrag.pipeline import GraphRAGPipeline, evaluate_graphrag_modes
from orion.kg.builder import build_industrial_kg
from orion.reproducibility import Timer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/m2_graphrag.yaml")
    parser.add_argument("--backend", choices=["networkx", "neo4j"], default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.backend:
        cfg["kg"]["backend"] = args.backend
    run_dir = create_run_dir(cfg)
    manifest = base_manifest(cfg)

    modes = cfg["graphrag"].get("modes", ["dense_rag", "kg_only", "graphrag", "graphrag_gnn"])
    per_mode: dict[str, list[dict]] = {m: [] for m in modes}
    saved_reports = []

    with Timer("m2_graphrag") as t:
        for seed in cfg.get("seeds", [0, 1, 2]):
            corpus = build_industrial_kg(
                seed=seed,
                n_incidents_per_fault=cfg["kg"].get("n_incidents_per_fault", 30),
                backend=cfg["kg"].get("backend", "networkx"),
            )
            bundle = build_pyg_dataset(corpus.store, fault_classes=corpus.fault_modes, seed=seed)
            _, _, node_embs = train_gnn_experiment(
                arch=cfg["gnn"].get("arch", "graphsage"),
                bundle=bundle,
                seed=seed,
                hidden_dim=cfg["gnn"].get("hidden_dim", 64),
                emb_dim=cfg["gnn"].get("emb_dim", 64),
                epochs=cfg["gnn"].get("epochs", 100),
            )
            pipeline = GraphRAGPipeline(corpus.store, corpus.documents, node_embeddings=node_embs, seed=seed)
            res, reports = evaluate_graphrag_modes(
                pipeline,
                corpus.queries,
                modes=modes,
                top_k=cfg["graphrag"].get("top_k", 5),
                hops=cfg["graphrag"].get("hops", 2),
            )
            for m in modes:
                per_mode[m].append(res[m])
            if seed == cfg.get("seeds", [0])[0]:
                saved_reports = reports
            corpus.store.close()

    keys = ["ndcg@5", "recall@5", "fault_acc", "procedure_acc", "path_coverage", "faithfulness"]
    summary = aggregate(per_mode, keys)
    manifest["elapsed_seconds"] = t.seconds
    write_json(run_dir / "manifest.json", manifest)
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "diagnostic_reports.json", saved_reports)

    table = markdown_table(
        summary,
        keys=keys,
        labels=["nDCG@5", "Recall@5", "Fault Acc", "SOP Acc", "Path Cov", "Faithful"],
        pct=True,
        index_name="mode",
    )
    md = f"# Month 2 — Graph RAG Ablation\n\n{table}\n"
    (run_dir / "summary.md").write_text(md, encoding="utf-8")
    print(f"Saved Month 2 Graph RAG run to {run_dir}")
    print(table)


if __name__ == "__main__":
    main()
