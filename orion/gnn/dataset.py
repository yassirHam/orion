"""Leak-free conversion from ORION GraphStore to PyTorch Geometric Data.

Leakage prevention guarantees (unit-tested in tests/test_gnn.py):
1. Node classification (fault-mode diagnosis on Incident nodes):
   - ``CAUSED_BY`` and ``MITIGATED_BY`` edges touching Incident nodes are REMOVED
     from the message-passing graph so the GNN cannot shortcut directly to the label.
   - Incident node features exclude ``fault_label`` and ``split``.
   - Stratified train / val / test split over Incident nodes (60 / 20 / 20).
2. Link prediction (predicting Incident -> Procedure ``MITIGATED_BY`` links):
   - Validation and test positive edges are strictly removed from the message-passing
     ``train_edge_index``; no validation or test target edge ever leaks into aggregation.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from torch_geometric.data import Data

from orion.kg.schema import NODE_TYPES, RELATION_TYPES
from orion.kg.store import GraphStore


@dataclass
class GraphDatasetBundle:
    data: Data
    node_ids: list[str]
    node_to_idx: dict[str, int]
    fault_classes: list[str]
    # Link prediction splits (Incident -> Procedure MITIGATED_BY)
    lp_train_edge_index: torch.Tensor
    lp_train_pos: torch.Tensor
    lp_val_pos: torch.Tensor
    lp_val_neg: torch.Tensor
    lp_test_pos: torch.Tensor
    lp_test_neg: torch.Tensor


def _build_node_features(
    store: GraphStore,
    node_ids: list[str],
    text_dim: int = 24,
    seed: int = 0,
    mask_incident_text: bool = False,
) -> np.ndarray:
    """One-hot node type + L2-normalized SVD text features + numeric telemetry."""
    nodes = [store.get_node(nid) for nid in node_ids]
    type_to_idx = {t: i for i, t in enumerate(NODE_TYPES)}
    sev_map = {"low": 0.25, "medium": 0.5, "high": 0.75, "critical": 1.0}

    type_oh = np.zeros((len(nodes), len(NODE_TYPES)), dtype=np.float32)
    telemetry = np.zeros((len(nodes), 3), dtype=np.float32)
    texts: list[str] = []

    for i, node in enumerate(nodes):
        assert node is not None
        type_oh[i, type_to_idx[node.node_type]] = 1.0
        if node.node_type == "Incident":
            # Only observable telemetry — never fault_label
            telemetry[i, 0] = sev_map.get(str(node.properties.get("severity", "medium")), 0.5)
            telemetry[i, 1] = float(node.properties.get("rul_estimate", 50.0)) / 125.0
            telemetry[i, 2] = float(node.properties.get("vision_score", 0.5))
            texts.append("incident telemetry observation" if mask_incident_text else node.description)
        else:
            texts.append(node.text_representation())

    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)
    tfidf = vec.fit_transform(texts)
    n_comp = max(2, min(text_dim, tfidf.shape[0] - 1, tfidf.shape[1] - 1))
    svd = TruncatedSVD(n_components=n_comp, random_state=seed)
    z = svd.fit_transform(tfidf).astype(np.float32)
    z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-12)
    if z.shape[1] < text_dim:
        pad = np.zeros((z.shape[0], text_dim - z.shape[1]), dtype=np.float32)
        z = np.hstack([z, pad])

    return np.hstack([type_oh, telemetry, z]).astype(np.float32)


def build_pyg_dataset(
    store: GraphStore,
    fault_classes: list[str],
    seed: int = 0,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    text_dim: int = 24,
    mask_incident_text: bool = False,
) -> GraphDatasetBundle:
    """Convert GraphStore into a leak-free PyTorch Geometric Data bundle."""
    rng = np.random.default_rng(seed)
    all_nodes = sorted(store.all_nodes(), key=lambda n: n.node_id)
    node_ids = [n.node_id for n in all_nodes]
    node_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    fault_to_idx = {f: i for i, f in enumerate(fault_classes)}
    rel_to_idx = {r: i for i, r in enumerate(RELATION_TYPES)}

    x = torch.from_numpy(
        _build_node_features(
            store, node_ids, text_dim=text_dim, seed=seed, mask_incident_text=mask_incident_text
        )
    )

    # Incident labels & stratified train/val/test split
    num_nodes = len(node_ids)
    y = torch.full((num_nodes,), -1, dtype=torch.long)
    train_mask = torch.zeros(num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(num_nodes, dtype=torch.bool)

    incidents_by_class: dict[int, list[int]] = {i: [] for i in range(len(fault_classes))}
    incident_indices: set[int] = set()
    for i, node in enumerate(all_nodes):
        if node.node_type == "Incident":
            lbl = fault_to_idx[str(node.properties["fault_label"])]
            y[i] = lbl
            incidents_by_class[lbl].append(i)
            incident_indices.add(i)

    for cls_idx, idxs in incidents_by_class.items():
        perm = rng.permutation(idxs)
        n = len(perm)
        n_tr = max(1, int(round(n * train_ratio)))
        n_va = max(1, int(round(n * val_ratio)))
        if n_tr + n_va >= n:
            n_tr = max(1, n - 2)
            n_va = 1
        train_mask[perm[:n_tr]] = True
        val_mask[perm[n_tr : n_tr + n_va]] = True
        test_mask[perm[n_tr + n_va :]] = True

    # Build leak-free message-passing edges for Task 1 (exclude Incident -> Fault/Procedure target edges)
    src_list: list[int] = []
    dst_list: list[int] = []
    etype_list: list[int] = []

    mitigated_pairs: list[tuple[int, int]] = []
    proc_indices = [node_to_idx[n.node_id] for n in all_nodes if n.node_type == "Procedure"]

    for edge in store.all_edges():
        u = node_to_idx[edge.source]
        v = node_to_idx[edge.target]
        is_inc_target = (u in incident_indices or v in incident_indices) and edge.relation in {
            "CAUSED_BY",
            "MITIGATED_BY",
        }
        if edge.relation == "MITIGATED_BY" and u in incident_indices:
            mitigated_pairs.append((u, v))
        if is_inc_target:
            continue  # Strictly excluded from Task-1 message passing!
        r_idx = rel_to_idx[edge.relation]
        # Undirected message passing for PyG GCN/SAGE/GAT
        src_list.extend([u, v])
        dst_list.extend([v, u])
        etype_list.extend([r_idx, r_idx])

    edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
    edge_type = torch.tensor(etype_list, dtype=torch.long)

    # Link prediction splits on Incident -> Procedure (MITIGATED_BY), aligned with incident split!
    lp_tr_pos, lp_va_pos, lp_te_pos = [], [], []
    pos_set = set(mitigated_pairs)
    for u, v in mitigated_pairs:
        if train_mask[u]:
            lp_tr_pos.append((u, v))
        elif val_mask[u]:
            lp_va_pos.append((u, v))
        else:
            lp_te_pos.append((u, v))

    def _sample_negs(pos_pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
        negs = []
        for u, _ in pos_pairs:
            candidates = [p for p in proc_indices if (u, p) not in pos_set]
            if candidates:
                neg_v = int(rng.choice(candidates))
                negs.append((u, neg_v))
        return negs

    lp_va_neg = _sample_negs(lp_va_pos)
    lp_te_neg = _sample_negs(lp_te_pos)

    def _to_edge_tensor(pairs: list[tuple[int, int]]) -> torch.Tensor:
        if not pairs:
            return torch.zeros((2, 0), dtype=torch.long)
        return torch.tensor([[u for u, _ in pairs], [v for _, v in pairs]], dtype=torch.long)

    # Message passing edge_index for link prediction: base observable graph ONLY (no val/test target edges!)
    lp_train_edge_index = edge_index.clone()

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_type=edge_type,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_nodes=num_nodes,
    )
    return GraphDatasetBundle(
        data=data,
        node_ids=node_ids,
        node_to_idx=node_to_idx,
        fault_classes=fault_classes,
        lp_train_edge_index=lp_train_edge_index,
        lp_train_pos=_to_edge_tensor(lp_tr_pos),
        lp_val_pos=_to_edge_tensor(lp_va_pos),
        lp_val_neg=_to_edge_tensor(lp_va_neg),
        lp_test_pos=_to_edge_tensor(lp_te_pos),
        lp_test_neg=_to_edge_tensor(lp_te_neg),
    )
