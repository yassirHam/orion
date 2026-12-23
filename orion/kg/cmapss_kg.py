"""Real-data NASA C-MAPSS -> Knowledge Graph (Neo4j / NetworkX) + PyG GNN dataset.

Uses the official SHA-256 verified NASA C-MAPSS turbofan trajectories
(``data/cmapss/train_FD00x.txt``, ``test_FD00x.txt``, ``RUL_FD00x.txt``) loaded
via ``orion.timeseries.cmapss`` with per-regime normalization fitted strictly
on training engines (zero test leakage).

Health-stage classification task on real turbofan engines:
  - 0: ``healthy``   (RUL > 80 cycles)
  - 1: ``degrading`` (30 < RUL <= 80 cycles)
  - 2: ``critical``  (RUL <= 30 cycles)
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_geometric.data import Data

from orion.gnn.dataset import GraphDatasetBundle
from orion.kg.builder import Document
from orion.kg.schema import EntityNode, NODE_TYPES, RELATION_TYPES, RelationEdge
from orion.kg.store import GraphStore, create_store
from orion.timeseries.cmapss import N_CONDITIONS, SENSORS, fit_normaliser, read_table

HEALTH_CLASSES: list[str] = ["healthy", "degrading", "critical"]

# Official NASA C-MAPSS physical sensor metadata (Saxena et al., PHM 2008)
CMAPSS_SENSOR_META: dict[str, tuple[str, str]] = {
    "s2": ("T24 LPC Outlet Temp", "Low-pressure compressor outlet temperature (R)."),
    "s3": ("T30 HPC Outlet Temp", "High-pressure compressor outlet temperature (R)."),
    "s4": ("T50 LPT Outlet Temp", "Low-pressure turbine outlet temperature (R)."),
    "s6": ("P15 Bypass Duct Press", "Total pressure in bypass duct (psia)."),
    "s7": ("P30 HPC Outlet Press", "Total pressure at HPC outlet (psia)."),
    "s8": ("Nf Physical Fan Speed", "Physical fan rotational speed (rpm)."),
    "s9": ("Nc Physical Core Speed", "Physical core shaft speed (rpm)."),
    "s10": ("epr Engine Press Ratio", "Engine pressure ratio P50/P2."),
    "s11": ("Ps30 HPC Static Press", "Static pressure at HPC outlet (psia)."),
    "s12": ("phi Fuel Flow Ratio", "Ratio of fuel flow to Ps30 (pps/psi)."),
    "s13": ("NRf Corrected Fan Speed", "Corrected fan speed (rpm)."),
    "s14": ("NRc Corrected Core Speed", "Corrected core speed (rpm)."),
    "s15": ("BPR Bypass Ratio", "Bypass airflow ratio."),
    "s17": ("htBleed Bleed Enthalpy", "Bleed enthalpy extraction."),
    "s20": ("W31 HPT Coolant Bleed", "High-pressure turbine coolant bleed (lbm/s)."),
    "s21": ("W32 LPT Coolant Bleed", "Low-pressure turbine coolant bleed (lbm/s)."),
}


def rul_to_health_class(rul: float) -> int:
    if rul > 80.0:
        return 0  # healthy
    if rul > 30.0:
        return 1  # degrading
    return 2      # critical


def _window_summary_features(win: np.ndarray) -> np.ndarray:
    """Summarize a [W, F] normalized sensor window into [4*F] physical features:
    last-5-cycle mean, full-window mean, window std, and linear trend slope."""
    last5 = win[-5:].mean(axis=0)
    mean = win.mean(axis=0)
    std = win.std(axis=0)
    t = np.linspace(-1.0, 1.0, win.shape[0], dtype=np.float32)
    slope = (t[:, None] * (win - mean[None, :])).mean(axis=0)
    return np.concatenate([last5, mean, std, slope]).astype(np.float32)


@dataclass
class RealCMAPSSGraphBundle:
    subset: str
    store: GraphStore
    pyg_bundle: GraphDatasetBundle
    documents: list[Document]
    test_engine_ids: list[str]
    test_true_rul: np.ndarray
    test_true_classes: np.ndarray
    feature_names: list[str]


def build_real_cmapss_kg_and_pyg(
    root: str | Path = "data/cmapss",
    subset: str = "FD001",
    window: int = 30,
    knn_k: int = 6,
    seed: int = 0,
    backend: str = "networkx",
    **store_kwargs: Any,
) -> RealCMAPSSGraphBundle:
    """Ingest real NASA C-MAPSS trajectories into GraphStore & build a leak-free PyG Data graph."""
    rng = np.random.default_rng(seed)
    base = Path(root)
    tr_raw = read_table(base / f"train_{subset}.txt")
    te_raw = read_table(base / f"test_{subset}.txt")
    te_rul_raw = np.loadtxt(base / f"RUL_{subset}.txt", dtype=np.float64)

    # Fit regime normalizer strictly on training engines (zero test leakage!)
    units = np.unique(tr_raw[:, 0]).astype(int)
    perm = rng.permutation(units)
    n_val = max(1, int(round(0.20 * len(units))))
    val_units = set(perm[:n_val].tolist())
    train_units = set(perm[n_val:].tolist())
    assert not (val_units & train_units)

    tr_mask_rows = np.isin(tr_raw[:, 0].astype(int), list(train_units))
    norm = fit_normaliser(
        tr_raw[tr_mask_rows, 2:5],
        tr_raw[tr_mask_rows, 5:],
        n_conditions=N_CONDITIONS[subset],
        seed=seed,
    )
    feat_names = [SENSORS[i] for i in norm.sensor_idx]
    n_f = len(feat_names)

    # Extract real engine snapshots: 3 per train/val engine (early/mid/late), 1 official last window per test engine
    snapshots: list[dict[str, Any]] = []

    def _pad_window(feat: np.ndarray) -> np.ndarray:
        if len(feat) < window:
            return np.concatenate([np.repeat(feat[:1], window - len(feat), axis=0), feat], axis=0)
        return feat[-window:]

    for u in sorted(units):
        rows = tr_raw[tr_raw[:, 0].astype(int) == u]
        rows = rows[np.argsort(rows[:, 1])]
        feat = norm.transform(rows[:, 2:5], rows[:, 5:])
        max_cyc = float(rows[:, 1].max())
        ruls = np.minimum(max_cyc - rows[:, 1], 125.0)
        split = "val" if u in val_units else "train"

        # Sample 1 snapshot from each health stage present in this real engine's life
        for target_cls in (0, 1, 2):
            idxs = [i for i, r in enumerate(ruls) if rul_to_health_class(float(r)) == target_cls and i >= 5]
            if not idxs:
                continue
            pick = int(rng.choice(idxs))
            win = _pad_window(feat[: pick + 1])
            snapshots.append({
                "node_id": f"{subset}_{split}_u{u:03d}_c{target_cls}",
                "unit": int(u),
                "split": split,
                "rul": float(ruls[pick]),
                "label": target_cls,
                "vec": _window_summary_features(win),
                "last5": win[-5:].mean(axis=0),
            })

    # Official NASA test engines (last window only!)
    test_units = np.unique(te_raw[:, 0]).astype(int)
    test_engine_ids: list[str] = []
    test_ruls: list[float] = []
    test_classes: list[int] = []
    for idx_u, u in enumerate(sorted(test_units)):
        rows = te_raw[te_raw[:, 0].astype(int) == u]
        rows = rows[np.argsort(rows[:, 1])]
        feat = norm.transform(rows[:, 2:5], rows[:, 5:])
        win = _pad_window(feat)
        true_rul = float(min(te_rul_raw[idx_u], 125.0))
        cls = rul_to_health_class(true_rul)
        nid = f"{subset}_test_u{u:03d}"
        test_engine_ids.append(nid)
        test_ruls.append(true_rul)
        test_classes.append(cls)
        snapshots.append({
            "node_id": nid,
            "unit": int(u),
            "split": "test",
            "rul": true_rul,
            "label": cls,
            "vec": _window_summary_features(win),
            "last5": win[-5:].mean(axis=0),
        })

    # Build GraphStore (NetworkX or live Neo4j 5.26)
    store = create_store(backend=backend, **store_kwargs)
    if backend == "neo4j":
        store.clear()

    asset_id = f"asset_cmapss_{subset}"
    comp_id = f"comp_cmapss_core_{subset}"
    fault_hpc = "fault_hpc_degradation"
    fault_fan = "fault_fan_degradation"
    proc_mon = "proc_routine_monitor"
    proc_wash = "proc_borescope_wash"
    proc_overhaul = "proc_immediate_overhaul"
    proc_by_cls = {0: proc_mon, 1: proc_wash, 2: proc_overhaul}

    nodes: list[EntityNode] = [
        EntityNode(asset_id, "Asset", f"NASA C-MAPSS Fleet {subset}", f"Real NASA turbofan fleet ({subset})."),
        EntityNode(comp_id, "Component", "Turbofan Core & HPC/Fan Assembly", "Primary rotating propulsion assembly."),
        EntityNode(fault_hpc, "FaultMode", "HPC Efficiency Degradation", "High-pressure compressor wear lowering RUL."),
        EntityNode(fault_fan, "FaultMode", "Fan Mass-Flow Degradation", "Intake fan efficiency loss (FD003/FD004)."),
        EntityNode(proc_mon, "Procedure", "SOP-100 Routine Telemetry Monitoring", "Healthy engine (RUL > 80): continue scheduled flight profile."),
        EntityNode(proc_wash, "Procedure", "SOP-101 Borescope & Compressor Wash", "Degrading engine (30 < RUL <= 80): schedule borescope and water wash."),
        EntityNode(proc_overhaul, "Procedure", "SOP-109 Immediate Shop Overhaul", "Critical engine (RUL <= 30): ground unit and perform immediate module overhaul."),
    ]
    edges: list[RelationEdge] = [
        RelationEdge(asset_id, comp_id, "HAS_COMPONENT", weight=1.0),
        RelationEdge(fault_hpc, proc_wash, "MITIGATED_BY", weight=1.0),
        RelationEdge(fault_hpc, proc_overhaul, "MITIGATED_BY", weight=1.0),
        RelationEdge(fault_fan, proc_overhaul, "MITIGATED_BY", weight=1.0),
    ]

    for sname in feat_names:
        s_title, s_desc = CMAPSS_SENSOR_META.get(sname, (sname, "NASA C-MAPSS sensor channel."))
        sid = f"sens_{sname}"
        nodes.append(EntityNode(sid, "Sensor", f"{sname} ({s_title})", s_desc))
        edges.append(RelationEdge(comp_id, sid, "MONITORED_BY", weight=1.0))
        target_f = fault_fan if sname in {"s8", "s13", "s15", "s2"} else fault_hpc
        edges.append(RelationEdge(sid, target_f, "INDICATES_FAULT", weight=0.9))

    documents: list[Document] = [
        Document("doc_sop_100", "SOP-100 Routine Monitoring", "Healthy turbofan (RUL > 80): nominal sensor drift across T24/T30/T50/Ps30.", [asset_id, proc_mon], "healthy", proc_mon, "sop"),
        Document("doc_sop_101", "SOP-101 Borescope & Wash", "Degrading turbofan (30 < RUL <= 80): elevated T30/T50 or Ps30 drift indicating HPC degradation; schedule borescope and water wash.", [asset_id, fault_hpc, proc_wash, "sens_s3", "sens_s4", "sens_s11"], "degrading", proc_wash, "sop"),
        Document("doc_sop_109", "SOP-109 Immediate Overhaul", "Critical turbofan (RUL <= 30): severe multi-sensor drift across T30, T50, Ps30, Nf, BPR; immediate grounding and shop overhaul required.", [asset_id, fault_hpc, fault_fan, proc_overhaul, "sens_s3", "sens_s4", "sens_s11", "sens_s15"], "critical", proc_overhaul, "sop"),
    ]

    for snap in snapshots:
        nid = snap["node_id"]
        abs_z = np.abs(snap["last5"])
        top3 = np.argsort(-abs_z)[:3]
        top_sids = [f"sens_{feat_names[i]}" for i in top3]
        top_desc = ", ".join(f"{feat_names[i]}(z={snap['last5'][i]:+.2f})" for i in top3)
        nodes.append(
            EntityNode(
                node_id=nid,
                node_type="Incident",
                name=f"Engine {nid}",
                description=f"Real NASA C-MAPSS {subset} unit {snap['unit']}: top sensor drifts {top_desc}.",
                properties={"split": snap["split"], "unit": snap["unit"]},
            )
        )
        edges.append(RelationEdge(nid, asset_id, "RECORDED_ON", weight=1.0))
        for sid in top_sids:
            edges.append(RelationEdge(nid, sid, "OBSERVED_SENSOR", weight=0.9))
        # Ground-truth SOP link (strictly excluded from message passing in PyG!)
        edges.append(RelationEdge(nid, proc_by_cls[snap["label"]], "MITIGATED_BY", weight=1.0))

    store.add_nodes(nodes)
    store.add_edges(edges)

    # Build leak-free PyTorch Geometric Data
    all_nodes = sorted(nodes, key=lambda n: n.node_id)
    node_ids = [n.node_id for n in all_nodes]
    node_to_idx = {nid: i for i, nid in enumerate(node_ids)}
    type_to_idx = {t: i for i, t in enumerate(NODE_TYPES)}
    rel_to_idx = {r: i for i, r in enumerate(RELATION_TYPES)}
    snap_by_id = {s["node_id"]: s for s in snapshots}

    feat_dim = len(NODE_TYPES) + 4 * n_f
    x = np.zeros((len(node_ids), feat_dim), dtype=np.float32)
    y = torch.full((len(node_ids),), -1, dtype=torch.long)
    train_mask = torch.zeros(len(node_ids), dtype=torch.bool)
    val_mask = torch.zeros(len(node_ids), dtype=torch.bool)
    test_mask = torch.zeros(len(node_ids), dtype=torch.bool)

    inc_indices: list[int] = []
    inc_vecs: list[np.ndarray] = []
    for i, node in enumerate(all_nodes):
        x[i, type_to_idx[node.node_type]] = 1.0
        if node.node_id in snap_by_id:
            s = snap_by_id[node.node_id]
            x[i, len(NODE_TYPES):] = s["vec"]
            y[i] = s["label"]
            if s["split"] == "train":
                train_mask[i] = True
            elif s["split"] == "val":
                val_mask[i] = True
            else:
                test_mask[i] = True
            inc_indices.append(i)
            inc_vecs.append(s["vec"])

    # Standardize incident sensor features using TRAIN snapshots only
    tr_idx_np = train_mask.numpy()
    mu = x[tr_idx_np, len(NODE_TYPES):].mean(axis=0)
    sd = np.maximum(x[tr_idx_np, len(NODE_TYPES):].std(axis=0), 1e-6)
    for i in inc_indices:
        x[i, len(NODE_TYPES):] = (x[i, len(NODE_TYPES):] - mu) / sd

    # Observable KG edges (strictly excluding Incident -> Procedure MITIGATED_BY!)
    src_l, dst_l, et_l = [], [], []
    inc_idx_set = set(inc_indices)
    mitigated_pairs: list[tuple[int, int]] = []
    for e in edges:
        u, v = node_to_idx[e.source], node_to_idx[e.target]
        if e.relation == "MITIGATED_BY" and u in inc_idx_set:
            mitigated_pairs.append((u, v))
            continue  # NEVER leak target SOP edge into message passing!
        r_idx = rel_to_idx[e.relation]
        src_l.extend([u, v])
        dst_l.extend([v, u])
        et_l.extend([r_idx, r_idx])

    # Unsupervised k-NN fleet similarity edges between engine snapshots (purely in standardized sensor space)
    inc_mat = np.stack([x[i, len(NODE_TYPES):] for i in inc_indices], axis=0)
    inc_norm = inc_mat / (np.linalg.norm(inc_mat, axis=1, keepdims=True) + 1e-12)
    sim = inc_norm @ inc_norm.T
    np.fill_diagonal(sim, -2.0)
    r_sim = rel_to_idx["AFFECTS_COMPONENT"]  # reuse valid relation id for fleet similarity in R-GCN
    for row_i, u in enumerate(inc_indices):
        nbrs = np.argsort(-sim[row_i])[:knn_k]
        for col_j in nbrs:
            v = inc_indices[int(col_j)]
            src_l.extend([u, v])
            dst_l.extend([v, u])
            et_l.extend([r_sim, r_sim])

    edge_index = torch.tensor([src_l, dst_l], dtype=torch.long)
    edge_type = torch.tensor(et_l, dtype=torch.long)

    # Link prediction splits (Incident -> Procedure SOP)
    proc_indices = [node_to_idx[p] for p in (proc_mon, proc_wash, proc_overhaul)]
    pos_set = set(mitigated_pairs)
    lp_tr, lp_va, lp_te = [], [], []
    for u, v in mitigated_pairs:
        if train_mask[u]:
            lp_tr.append((u, v))
        elif val_mask[u]:
            lp_va.append((u, v))
        else:
            lp_te.append((u, v))

    def _negs(pairs: list[tuple[int, int]]) -> list[tuple[int, int]]:
        out = []
        for u, _ in pairs:
            cands = [p for p in proc_indices if (u, p) not in pos_set]
            out.append((u, int(rng.choice(cands))))
        return out

    def _t(pairs: list[tuple[int, int]]) -> torch.Tensor:
        if not pairs:
            return torch.zeros((2, 0), dtype=torch.long)
        return torch.tensor([[u for u, _ in pairs], [v for _, v in pairs]], dtype=torch.long)

    data = Data(
        x=torch.from_numpy(x),
        edge_index=edge_index,
        edge_type=edge_type,
        y=y,
        train_mask=train_mask,
        val_mask=val_mask,
        test_mask=test_mask,
        num_nodes=len(node_ids),
    )
    pyg_bundle = GraphDatasetBundle(
        data=data,
        node_ids=node_ids,
        node_to_idx=node_to_idx,
        fault_classes=HEALTH_CLASSES,
        lp_train_edge_index=edge_index.clone(),
        lp_train_pos=_t(lp_tr),
        lp_val_pos=_t(lp_va),
        lp_val_neg=_t(_negs(lp_va)),
        lp_test_pos=_t(lp_te),
        lp_test_neg=_t(_negs(lp_te)),
    )

    return RealCMAPSSGraphBundle(
        subset=subset,
        store=store,
        pyg_bundle=pyg_bundle,
        documents=documents,
        test_engine_ids=test_engine_ids,
        test_true_rul=np.array(test_ruls, dtype=np.float32),
        test_true_classes=np.array(test_classes, dtype=np.int64),
        feature_names=feat_names,
    )
