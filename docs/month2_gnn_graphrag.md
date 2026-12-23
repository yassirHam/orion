# ORION Month 2 — PyTorch Geometric GNN & Grounded Graph RAG

Owner: **Jalal Grini** (pilot, Graphes · GNN · Graph RAG · récupération).
Code: `orion/gnn/`, `orion/graphrag/`, `scripts/run_gnn.py`, `scripts/run_graphrag.py`,
`configs/m2_gnn.yaml`, `configs/m2_graphrag.yaml`.

## 1. PyTorch Geometric GNN: Leak-Free Fault Diagnosis & Link Prediction

### Leakage Audit (enforced by `tests/test_gnn.py`)

Before trusting any GNN metric, two potential leakage paths were eliminated:

1. **Incident target-edge shortcut**: in the full KG, historical `Incident` nodes
   have `CAUSED_BY -> FaultMode` and `MITIGATED_BY -> Procedure` edges. Keeping
   those edges in message passing would let a 1-hop GNN read the label directly.
   `orion/gnn/dataset.py` **strictly strips** all `CAUSED_BY` and `MITIGATED_BY`
   edges touching `Incident` nodes before constructing `edge_index`, leaving only
   observable evidence (`RECORDED_ON`, `AFFECTS_COMPONENT`, `EXHIBITS_DEFECT`,
   `OBSERVED_SENSOR`) and the domain ontology backbone.
2. **Link prediction split isolation**: validation and test positive
   `Incident -> Procedure` pairs are strictly excluded from `lp_train_edge_index`.
   Stratified 60/20/20 splits over `Incident` nodes are seeded and disjoint.

Every architecture (`MLPBaseline`, `GCNModel`, `GraphSAGEModel`, `RGCNModel`,
`GATModel`) exposes `encode(x, edge_index, edge_type=...) -> Tensor[N, 64]` so
learned graph embeddings feed directly into `GNNRetriever` (Month 3) and future
multimodal fusion. In addition, `mc_dropout_uncertainty` estimates epistemic
uncertainty (predictive entropy) and `GATModel.explain_attention` ranks the
top-k influential KG edges per incident for explainability (XAI).

### Results A — Full Features (Text + Telemetry + Graph)

Run `20261223-050412_m2_gnn_pyg_0e79bcda24ff` (3 seeds, mean ± std, %):

| model | Test Acc | Macro-F1 | NC AUROC | LP AUROC | LP AP | MC Entropy | Params |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP (no graph) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.3 ± 0.9 | 99.4 ± 0.8 | 0.069 ± 0.04 | 15.4k |
| GCN | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | **100.0 ± 0.0** | **100.0 ± 0.0** | 0.392 ± 0.12 | 17.6k |
| GraphSAGE | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.5 ± 0.5 | 99.5 ± 0.5 | 0.594 ± 0.37 | 23.9k |
| R-GCN (typed KG) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.5 ± 0.5 | 99.5 ± 0.5 | 0.417 ± 0.26 | 42.8k |
| GAT (4 heads) | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.2 | 99.9 ± 0.2 | 0.641 ± 0.61 | 17.9k |

**Why did MLP also reach 100%?** Because incident text descriptions explicitly
name the asset and component. To test whether graph message passing truly adds
signal when free-text logs are unavailable or noisy, we ran a controlled
**telemetry-only ablation** (`--mask-incident-text`, executed live against Neo4j
5.26) where incident nodes carry only numeric telemetry `[severity, rul_estimate, vision_score]`.

### Results B — Telemetry-Only Ablation (`--mask-incident-text`, Structure Required)

Run `20261223-050456_m2_gnn_pyg_struct_only_5bd72309bcf9` (3 seeds, mean ± std, %):

| model | Test Acc | Macro-F1 | NC AUROC | LP AUROC | LP AP | MC Entropy | Params |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLP (no graph) | 13.0 ± 3.2 | 9.1 ± 3.5 | 48.6 ± 3.6 | 53.9 ± 12.7 | 56.4 ± 9.7 | 1.750 ± 0.06 | 15.4k |
| GCN | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | 99.0 ± 1.5 | 98.8 ± 2.0 | 1.040 ± 0.02 | 17.6k |
| **GraphSAGE** | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | 0.516 ± 0.20 | 23.9k |
| **R-GCN (typed KG)** | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | 99.9 ± 0.1 | 99.9 ± 0.1 | **0.350 ± 0.06** | 42.8k |
| **GAT (4 heads)** | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | **100.0 ± 0.0** | 1.080 ± 0.05 | 17.9k |

![GNN Ablation](jalal_gnn_ablation.png)

**Key takeaway**: without text shortcuts, the feature-only MLP collapses to near
random chance (13.0% accuracy, 53.9% LP AUROC, and 1.750 MC-Dropout entropy—near
the 6-class maximum $\ln 6 = 1.79$), while all four PyG architectures recover
**100.0% fault-diagnosis accuracy**. **GraphSAGE** and **GAT** reach
**100.0 ± 0.0% LP AUROC/AP**, while **R-GCN (`RGCNConv`)** reaches
**99.9 ± 0.1% LP AUROC/AP** with the **lowest epistemic uncertainty (0.350 MC
entropy)** because it explicitly models the 9 typed industrial KG relations.

---

## 2. Grounded Graph RAG Ablation

`orion/graphrag/pipeline.py` follows the same strict grounding discipline as
Yassir's VLM reports (`orion/vlm/vqa.py`): every fault verdict and recommended
SOP must be backed by explicit retrieved document citations and KG shortest-path
causal traces (e.g., `T30 HPC Outlet Temperature -> HPC Efficiency Degradation
-> SOP-101 HPC Borescope & Water Wash`), and optionally incorporates multimodal
telemetry (`vision_score`, `rul_cycles`).

Run `20261223-050546_m2_graphrag_386380764826` (4 query regimes including noisy
field tickets, 3 seeds, mean ± std, %):

| mode | nDCG@5 | Recall@5 | Fault Acc | SOP Acc | Path Cov | Faithful |
|---|---:|---:|---:|---:|---:|---:|
| `dense_rag` | 93.3 ± 0.1 | 42.3 ± 0.1 | **93.2 ± 1.1** | **93.2 ± 1.1** | 94.4 ± 0.0 | 100.0 ± 0.0 |
| `kg_only` | 93.0 ± 0.0 | 42.3 ± 0.0 | 92.6 ± 0.0 | 92.6 ± 0.0 | 97.4 ± 0.0 | 100.0 ± 0.0 |
| `graphrag` | 93.0 ± 0.2 | 42.3 ± 0.0 | 92.6 ± 0.0 | 92.6 ± 0.0 | **97.8 ± 0.0** | **100.0 ± 0.0** |
| **`graphrag_gnn`** | 93.2 ± 0.3 | 42.3 ± 0.1 | **93.2 ± 1.1** | **93.2 ± 1.1** | 97.7 ± 0.2 | **100.0 ± 0.0** |

Cross-axis integration: `orion/graphrag/tools.py` wraps Graph RAG and KG lookup
as LangGraph / OpenAI-compatible JSON-schema agent tools (`OrionGraphAgentToolkit`)
with multimodal urgency synthesis (`compute_multimodal_urgency`) fusing Vision
anomaly score, C-MAPSS RUL, and GNN uncertainty escalation.

### Findings

1. **Explainability & causal coverage gain**: Graph RAG increases causal
   ontology path coverage from **94.4% (`dense_rag`) to 97.8% (`graphrag`)** and
   attaches auditable multi-hop KG paths to every diagnostic report (`diagnostic_reports.json`),
   whereas `dense_rag` returns flat text snippets with zero causal graph trace.
2. **100% citation faithfulness**: every generated report cites only retrieved
   top-k documents whose fault mode and SOP agree with the verdict.
3. **Engineering bug caught during benchmarking**: initial `find_paths` used
   unbounded `nx.all_simple_paths`, which exploded combinatorially across
   incident hubs (>90s timeout). Switching to bounded `nx.all_shortest_paths`
   cut full 3-seed Graph RAG runtime to **49s** with identical causal traces.

## Reproduce

```bash
python -m scripts.run_gnn --config configs/m2_gnn.yaml
python -m scripts.run_gnn --config configs/m2_gnn.yaml --mask-incident-text
python -m scripts.run_graphrag --config configs/m2_graphrag.yaml
```
