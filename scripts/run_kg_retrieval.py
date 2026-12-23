"""Run ORION Month 1 — Industrial Knowledge Graph (Neo4j/NetworkX) & Retrieval."""
from __future__ import annotations

import argparse
from pathlib import Path

from orion.experiment import aggregate, base_manifest, create_run_dir, load_config, markdown_table, write_json
from orion.kg.builder import build_industrial_kg
from orion.kg.store import InMemoryGraphStore
from orion.reproducibility import Timer
from orion.retrieval.fusion import rank_from_scores
from orion.retrieval.metrics import evaluate_rankings
from orion.retrieval.retrievers import BM25Retriever, DenseRetriever, GraphRetriever


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/m1_kg_retrieval.yaml")
    parser.add_argument("--backend", choices=["networkx", "neo4j"], default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.backend:
        cfg["kg"]["backend"] = args.backend

    run_dir = create_run_dir(cfg)
    manifest = base_manifest(cfg)
    backend = cfg["kg"].get("backend", "networkx")
    store_kwargs = {}
    if backend == "neo4j":
        store_kwargs = {
            "uri": cfg["kg"].get("neo4j_uri", "bolt://localhost:7687"),
            "user": cfg["kg"].get("neo4j_user", "neo4j"),
            "password": cfg["kg"].get("neo4j_password", "orion_dev_pass"),
        }

    per_method: dict[str, list[dict]] = {"bm25": [], "dense": [], "kg_ppr": []}
    regime_records: dict[str, dict[str, list[dict]]] = {}
    kg_stats = {}

    with Timer("m1_kg_retrieval") as t:
        for seed in cfg.get("seeds", [0, 1, 2]):
            corpus = build_industrial_kg(
                seed=seed,
                n_incidents_per_fault=cfg["kg"].get("n_incidents_per_fault", 30),
                backend=backend,
                **store_kwargs,
            )
            if seed == cfg.get("seeds", [0])[0]:
                kg_stats = corpus.store.stats()
                if isinstance(corpus.store, InMemoryGraphStore):
                    corpus.store.save_json(run_dir / "kg_snapshot.json")

            retrievers = {
                "bm25": BM25Retriever().fit(corpus.documents, corpus.store),
                "dense": DenseRetriever(dim=cfg["retrieval"].get("dense_dim", 64), seed=seed).fit(
                    corpus.documents, corpus.store
                ),
                "kg_ppr": GraphRetriever(alpha=cfg["retrieval"].get("ppr_alpha", 0.80)).fit(
                    corpus.documents, corpus.store
                ),
            }

            rel_sets = [set(q.relevant_doc_ids) for q in corpus.queries]
            ks = tuple(cfg["retrieval"].get("top_k", [1, 3, 5, 10]))

            for name, ret in retrievers.items():
                rankings = [rank_from_scores(ret.score(q.query)) for q in corpus.queries]
                m = evaluate_rankings(rankings, rel_sets, ks=ks)
                per_method[name].append(m)

                # Per-query-regime breakdown
                for regime in sorted({q.query_type for q in corpus.queries}):
                    idx = [i for i, q in enumerate(corpus.queries) if q.query_type == regime]
                    rm = evaluate_rankings([rankings[i] for i in idx], [rel_sets[i] for i in idx], ks=(5,))
                    regime_records.setdefault(f"{name}:{regime}", []).append(rm)

            corpus.store.close()

    keys = ["mrr", "map", "ndcg@5", "recall@5", "hit@5"]
    summary = aggregate(per_method, keys)
    regime_summary = aggregate(regime_records, ["mrr", "ndcg@5", "recall@5"])

    manifest["kg_stats"] = kg_stats
    manifest["elapsed_seconds"] = t.seconds
    write_json(run_dir / "manifest.json", manifest)
    write_json(run_dir / "summary.json", summary)
    write_json(run_dir / "regime_summary.json", regime_summary)

    table = markdown_table(
        summary,
        keys=keys,
        labels=["MRR", "MAP", "nDCG@5", "Recall@5", "Hit@5"],
        pct=True,
        index_name="retriever",
    )
    regime_table = markdown_table(
        regime_summary,
        keys=["mrr", "ndcg@5", "recall@5"],
        labels=["MRR", "nDCG@5", "Recall@5"],
        pct=True,
        index_name="retriever:regime",
    )
    md = (
        f"# Month 1 — Knowledge Graph & Retrieval ({backend})\n\n"
        f"Nodes: {kg_stats.get('num_nodes')}, Edges: {kg_stats.get('num_edges')}\n\n"
        f"## Overall (mean ± std over {len(cfg.get('seeds', [0,1,2]))} seeds)\n\n{table}\n\n"
        f"## By query regime\n\n{regime_table}\n"
    )
    (run_dir / "summary.md").write_text(md, encoding="utf-8")
    print(f"Saved Month 1 KG + Retrieval run to {run_dir}")
    print(table)


if __name__ == "__main__":
    main()
