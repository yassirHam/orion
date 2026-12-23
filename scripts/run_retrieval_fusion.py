"""Run ORION Month 3 — Retrieval Fusion & Paired Bootstrap Ablation Study."""
from __future__ import annotations

import argparse
import numpy as np

from orion.experiment import aggregate, base_manifest, create_run_dir, load_config, markdown_table, write_json
from orion.gnn.dataset import build_pyg_dataset
from orion.gnn.train import train_gnn_experiment
from orion.kg.builder import QueryItem, build_industrial_kg
from orion.reproducibility import Timer
from orion.retrieval.fusion import (
    CalibratedScoreFusion,
    naive_average_fusion,
    rank_from_scores,
    reciprocal_rank_fusion,
)
from orion.retrieval.metrics import evaluate_rankings, ndcg_at_k, paired_bootstrap_ir, per_query_metric
from orion.retrieval.retrievers import BM25Retriever, DenseRetriever, GNNRetriever, GraphRetriever


def _stratified_query_split(queries: list[QueryItem], val_fraction: float, seed: int) -> tuple[list[QueryItem], list[QueryItem]]:
    rng = np.random.default_rng(seed)
    val_q, test_q = [], []
    by_type: dict[str, list[QueryItem]] = {}
    for q in queries:
        by_type.setdefault(q.query_type, []).append(q)
    for qtype in sorted(by_type):
        items = by_type[qtype]
        perm = rng.permutation(len(items))
        n_val = max(1, int(round(len(items) * val_fraction)))
        val_idx = set(perm[:n_val].tolist())
        for i, item in enumerate(items):
            if i in val_idx:
                val_q.append(item)
            else:
                test_q.append(item)
    return val_q, test_q


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/m3_retrieval_fusion.yaml")
    parser.add_argument("--backend", choices=["networkx", "neo4j"], default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.backend:
        cfg["kg"]["backend"] = args.backend
    run_dir = create_run_dir(cfg)
    manifest = base_manifest(cfg)

    methods = [
        "bm25",
        "dense",
        "kg_ppr",
        "gnn",
        "naive_avg",
        "rrf",
        "calibrated_z_mean",
        "calibrated_z_weighted",
    ]
    per_method: dict[str, list[dict]] = {m: [] for m in methods}
    bootstrap_results: dict[str, dict] = {}
    learned_weights: list[dict] = []

    f_cfg = cfg.get("fusion", {})
    val_frac = f_cfg.get("val_fraction", 0.40)
    rrf_k = f_cfg.get("rrf_k", 60)
    grid_step = f_cfg.get("grid_step", 0.2)
    n_boot = f_cfg.get("bootstrap", 1000)

    with Timer("m3_retrieval_fusion") as t:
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

            retrievers = {
                "bm25": BM25Retriever().fit(corpus.documents, corpus.store),
                "dense": DenseRetriever(dim=64, seed=seed).fit(corpus.documents, corpus.store),
                "kg_ppr": GraphRetriever(alpha=0.80).fit(corpus.documents, corpus.store),
                "gnn": GNNRetriever(node_embs).fit(corpus.documents, corpus.store),
            }

            val_q, test_q = _stratified_query_split(corpus.queries, val_fraction=val_frac, seed=seed)
            val_rels = [set(q.relevant_doc_ids) for q in val_q]
            test_rels = [set(q.relevant_doc_ids) for q in test_q]

            val_scores = [{n: r.score(q.query) for n, r in retrievers.items()} for q in val_q]
            test_scores = [{n: r.score(q.query) for n, r in retrievers.items()} for q in test_q]

            cal_mean = CalibratedScoreFusion(mode="z_mean").fit(val_scores)
            cal_weighted = CalibratedScoreFusion(mode="z_weighted").fit(
                val_scores, val_relevant_sets=val_rels, grid_step=grid_step
            )
            learned_weights.append({"seed": seed, "weights": cal_weighted.weights})

            rankings_by_method: dict[str, list[list[str]]] = {m: [] for m in methods}
            for qs in test_scores:
                for n in ("bm25", "dense", "kg_ppr", "gnn"):
                    rankings_by_method[n].append(rank_from_scores(qs[n]))
                rankings_by_method["naive_avg"].append(rank_from_scores(naive_average_fusion(qs)))
                rankings_by_method["rrf"].append(rank_from_scores(reciprocal_rank_fusion(qs, k=rrf_k)))
                rankings_by_method["calibrated_z_mean"].append(rank_from_scores(cal_mean.fuse(qs)))
                rankings_by_method["calibrated_z_weighted"].append(rank_from_scores(cal_weighted.fuse(qs)))

            for m in methods:
                per_method[m].append(evaluate_rankings(rankings_by_method[m], test_rels, ks=(1, 3, 5, 10)))

            # Paired bootstrap on seed 0: each fusion strategy vs best single retriever on test nDCG@5
            if seed == cfg.get("seeds", [0])[0]:
                single_ndcgs = {
                    n: per_query_metric(rankings_by_method[n], test_rels, lambda r, rel: ndcg_at_k(r, rel, k=5))
                    for n in ("bm25", "dense", "kg_ppr", "gnn")
                }
                best_single = max(single_ndcgs, key=lambda n: float(np.mean(single_ndcgs[n])))
                bootstrap_results["best_single"] = best_single
                for fm in ("naive_avg", "rrf", "calibrated_z_mean", "calibrated_z_weighted"):
                    f_ndcg = per_query_metric(rankings_by_method[fm], test_rels, lambda r, rel: ndcg_at_k(r, rel, k=5))
                    bootstrap_results[fm] = paired_bootstrap_ir(f_ndcg, single_ndcgs[best_single], n_boot=n_boot, seed=seed)

            corpus.store.close()

    keys = ["mrr", "map", "ndcg@5", "recall@5", "hit@5"]
    summary = aggregate(per_method, keys)
    manifest["elapsed_seconds"] = t.seconds
    manifest["learned_weights"] = learned_weights
    write_json(run_dir / "manifest.json", manifest)
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "bootstrap.json", bootstrap_results)

    table = markdown_table(
        summary,
        keys=keys,
        labels=["MRR", "MAP", "nDCG@5", "Recall@5", "Hit@5"],
        pct=True,
        index_name="method",
    )
    md = f"# Month 3 — Retrieval Fusion Ablation\n\n{table}\n\n## Paired Bootstrap (nDCG@5 vs {bootstrap_results.get('best_single')})\n\n"
    for fm in ("naive_avg", "rrf", "calibrated_z_mean", "calibrated_z_weighted"):
        b = bootstrap_results.get(fm, {})
        if b:
            md += f"- **{fm}**: diff = {100*b['diff']:+.2f} pp, 95% CI [{100*b['ci95'][0]:+.2f}, {100*b['ci95'][1]:+.2f}], p(<=0) = {b['p_le_0']:.3f}\n"
    (run_dir / "summary.md").write_text(md, encoding="utf-8")
    print(f"Saved Month 3 Retrieval Fusion run to {run_dir}")
    print(table)


if __name__ == "__main__":
    main()
