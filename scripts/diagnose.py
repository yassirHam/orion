"""Interactive CLI for live ORION Graph RAG industrial diagnosis.

Example usage (in-memory NetworkX or live Neo4j):
    python -m scripts.diagnose --query "T30 HPC Outlet Temperature rise on turbofan" --rul 32.0 --vision-score 0.91
    python -m scripts.diagnose --query "Tooth flank bulge on 3D-ADAM rack gear" --backend neo4j --json
"""
from __future__ import annotations

import argparse
import json

from orion.graphrag.pipeline import GraphRAGPipeline
from orion.kg.builder import build_industrial_kg


def run_diagnosis(
    query: str,
    mode: str = "graphrag",
    backend: str = "networkx",
    top_k: int = 5,
    hops: int = 2,
    vision_score: float | None = None,
    rul_cycles: float | None = None,
    seed: int = 0,
) -> dict:
    corpus = build_industrial_kg(seed=seed, n_incidents_per_fault=30, backend=backend)
    try:
        pipe = GraphRAGPipeline(corpus.store, corpus.documents, seed=seed)
        rep = pipe.diagnose(
            query=query,
            mode=mode,
            top_k=top_k,
            hops=hops,
            vision_score=vision_score,
            rul_cycles=rul_cycles,
        )
        out = rep.to_dict()
        out["kg_backend"] = backend
        out["kg_stats"] = corpus.store.stats()
        return out
    finally:
        corpus.store.close()


def format_report_text(report: dict) -> str:
    lines = [
        "=" * 72,
        f"ORION GRAPH RAG DIAGNOSIS  [mode={report['mode']} | backend={report['kg_backend']}]",
        "=" * 72,
        f"Query          : {report['query']}",
        f"Linked KG Nodes: {', '.join(report['linked_entities']) or 'none'}",
        f"Predicted Fault: {report['predicted_fault_mode']}",
        f"Recommended SOP: {report['recommended_procedure']}",
        f"Citations      : {', '.join(report['citations'])}",
        "",
        "Causal KG Traces:",
    ]
    for p in report["causal_paths"][:5]:
        lines.append(f"  - {p}")
    lines.extend(["", "Grounded Summary:", f"  {report['grounded_summary']}", "=" * 72])
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--query", required=True, help="Industrial anomaly or maintenance query.")
    ap.add_argument("--mode", choices=["dense_rag", "kg_only", "graphrag"], default="graphrag")
    ap.add_argument("--backend", choices=["networkx", "neo4j"], default="networkx")
    ap.add_argument("--top-k", type=int, default=5)
    ap.add_argument("--hops", type=int, default=2)
    ap.add_argument("--vision-score", type=float, default=None)
    ap.add_argument("--rul", type=float, default=None, help="Estimated RUL in cycles.")
    ap.add_argument("--json", action="store_true", help="Emit JSON instead of formatted text.")
    args = ap.parse_args()

    result = run_diagnosis(
        query=args.query,
        mode=args.mode,
        backend=args.backend,
        top_k=args.top_k,
        hops=args.hops,
        vision_score=args.vision_score,
        rul_cycles=args.rul,
    )
    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print(format_report_text(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
