"""Seeded industrial Knowledge Graph, document corpus, and diagnostic query benchmark.

Domain coverage mirrors the rest of ORION:
- Turbofan propulsion (NASA C-MAPSS FD001-FD004): HPC & fan degradation, sensors T24/T30/T50/P30/Nf/Nc/Ps30/phi
- Additive-manufactured gears (3D-ADAM): spurgear, helicalgear2, rackgear, spiralgear; bulge/cut/hole/extrusion defects
- Surface & assembly inspection (MVTec AD): bottle, cable, hazelnut, metal_nut, screw, carpet, leather
"""
from __future__ import annotations

from dataclasses import dataclass, field
import random
from typing import Any

from .schema import EntityNode, RelationEdge
from .store import GraphStore, InMemoryGraphStore


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    linked_entities: list[str]
    fault_mode: str
    procedure_id: str
    doc_type: str = "incident"


@dataclass
class QueryItem:
    query_id: str
    query: str
    query_type: str  # "lexical_lookup" | "semantic_paraphrase" | "multi_hop_causal"
    relevant_doc_ids: list[str]
    target_fault_mode: str
    target_procedure_id: str
    seed_entities: list[str] = field(default_factory=list)
    expected_path_nodes: list[str] = field(default_factory=list)


@dataclass
class IndustrialCorpus:
    store: GraphStore
    documents: list[Document]
    queries: list[QueryItem]
    fault_modes: list[str]


# Canonical domain ontology bridging C-MAPSS, 3D-ADAM, and MVTec AD
_DOMAIN_ONTOLOGY: list[dict[str, Any]] = [
    {
        "asset": ("asset_turbofan_hpc", "C-MAPSS Turbofan Unit", "Commercial turbofan engine monitored across 21 channels (FD001-FD004)."),
        "component": ("comp_hpc_blades", "High-Pressure Compressor Blades", "Rotating airfoil stage compressing core airflow before combustion."),
        "defect": ("def_blade_erosion", "Leading-Edge Blade Erosion", "Micro-pitting and tip clearance growth on compressor blades."),
        "sensors": [
            ("sens_T30", "T30 HPC Outlet Temperature", "Total temperature at HPC outlet rising under compressor efficiency loss."),
            ("sens_Ps30", "Ps30 Static Pressure", "Static pressure at HPC outlet drifting downward with blade wear."),
            ("sens_T50", "T50 LPT Outlet Temperature", "Exhaust temperature spike compensating for degraded core compression."),
        ],
        "fault": ("fault_hpc_degradation", "HPC Efficiency Degradation", "Progressive loss of high-pressure compressor pressure ratio lowering RUL."),
        "procedure": ("proc_borescope_wash", "SOP-101 HPC Borescope & Water Wash", "Perform borescope blade inspection, compressor water wash, and recalibrate fuel schedule."),
        "paraphrases": [
            "core compression stage losing thermal efficiency with elevated outlet heat",
            "downstream turbine gas temperature climbing as compressor static pressure drops",
            "accelerated turbofan wear pointing to rotating compressor airfoil fouling",
        ],
        "symptoms": ["outlet temperature rise", "static pressure drop", "tip clearance loss", "RUL below 45 cycles"],
    },
    {
        "asset": ("asset_turbofan_fan", "C-MAPSS Turbofan Bypass Assembly", "Front bypass fan assembly operating under multi-regime flight profiles (FD002/FD004)."),
        "component": ("comp_fan_rotor", "Bypass Fan Rotor", "Front intake fan rotor balancing bypass mass flow and shaft speed."),
        "defect": ("def_fan_imbalance", "Fan Blade Foreign Object Nick", "Asymmetric edge nick causing rotational vibration and bypass flow loss."),
        "sensors": [
            ("sens_Nf", "Nf Physical Fan Speed", "Physical rotational speed of the bypass fan shaft."),
            ("sens_T24", "T24 LPC Outlet Temperature", "Low-pressure compressor outlet temperature."),
            ("sens_vib_rms", "Fan Bearing Vibration RMS", "Broadband accelerometer RMS amplitude at front fan bearing."),
        ],
        "fault": ("fault_fan_degradation", "Fan Mass-Flow & Balance Degradation", "Degraded intake fan efficiency and harmonic shaft imbalance."),
        "procedure": ("proc_fan_rebalance", "SOP-102 Fan Trim Balance & Blade Blending", "Execute dynamic trim balancing, blend minor edge nicks, and verify vibration below 0.8 ips."),
        "paraphrases": [
            "front intake rotor vibration spike with unstable bypass shaft speed",
            "low pressure intake stage imbalance after debris ingestion",
            "harmonic oscillation at front fan housing during climb regime",
        ],
        "symptoms": ["shaft speed oscillation", "front bearing vibration", "LPC temperature drift", "RUL below 50 cycles"],
    },
    {
        "asset": ("asset_adam_rackgear", "3D-ADAM Additive Rack Gear Line", "Structured-light inspected additive-manufactured rack gears (MechMind Nano)."),
        "component": ("comp_rack_teeth", "Rack Gear Tooth Profile", "Linear involute tooth flank produced via fused filament fabrication."),
        "defect": ("def_over_extrusion", "Tooth Flank Over-Extrusion Bulge", "Excess filament bulge distorting tooth pitch and meshing clearance."),
        "sensors": [
            ("sens_depth_grad", "Structured-Light Depth Gradient", "Surface normal tilt derived from structured-light depth map."),
            ("sens_nozzle_temp", "Extruder Nozzle Thermocouple", "Hot-end temperature sensor tracking melt viscosity."),
        ],
        "fault": ("fault_extrusion_drift", "Thermal Extrusion Flow Drift", "Over-heated nozzle or stepper over-feed causing dimensional bulges."),
        "procedure": ("proc_extruder_recal", "SOP-201 Extruder PID & Flow-Rate Calibration", "Re-tune hot-end PID loop, calibrate e-steps, and verify depth-normal tolerance on test gear."),
        "paraphrases": [
            "excess plastic buildup along printed gear teeth measured by 3D depth scan",
            "dimensional swelling on linear gear flanks during additive manufacturing",
            "melt flow overshoot creating surface protrusions on polymer gear profile",
        ],
        "symptoms": ["depth normal distortion", "tooth pitch oversize", "nozzle temperature overshoot", "PatchCore RGB-D spike"],
    },
    {
        "asset": ("asset_adam_spurgear", "3D-ADAM Precision Spur & Helical Gears", "Rotary printed gears inspected via dual RGB + structured-light imaging."),
        "component": ("comp_gear_hub", "Gear Hub & Root Fillet", "Load-bearing gear web and root fillet between teeth."),
        "defect": ("def_root_cut_hole", "Under-Extrusion Void & Root Cut", "Missing material void or sharp cut at tooth root causing fatigue crack initiation."),
        "sensors": [
            ("sens_filament_tension", "Filament Feed Tension Sensor", "Inline load cell monitoring spool drag and under-feed stalls."),
            ("sens_rgb_patchcore", "RGB PatchCore Anomaly Score", "Visual anomaly score from frozen WideResNet-50 / DINOv2 memory bank."),
        ],
        "fault": ("fault_under_extrusion", "Filament Starvation & Delamination", "Partial nozzle clog or feed slip starving layers of polymer."),
        "procedure": ("proc_nozzle_purge", "SOP-202 Cold-Pull Nozzle Purge & Tension Reset", "Perform cold-pull nozzle cleaning, replace worn PTFE liner, and reset extruder gear tension."),
        "paraphrases": [
            "missing layer material and tiny cavities near gear tooth root",
            "polymer starvation leaving gaps in rotary printed gear web",
            "partial hot-end blockage producing hollow structural defects",
        ],
        "symptoms": ["material void at root", "feed tension spike", "high RGB anomaly score", "delamination crack"],
    },
    {
        "asset": ("asset_mvtec_cable", "MVTec Industrial Power Cable Cell", "Multi-conductor insulated cable assembly inspected by high-resolution vision."),
        "component": ("comp_cable_conductor", "Insulated Copper Conductors", "Tri-core copper wire bundle inside outer polymer jacket."),
        "defect": ("def_bent_wire_poke", "Bent Wire & Insulation Poke", "Kinked conductor or punctured jacket risking dielectric breakdown."),
        "sensors": [
            ("sens_hipot_leak", "Hi-Pot Leakage Current", "High-voltage dielectric insulation leakage current measurement."),
            ("sens_vit_aupro", "DINOv2 ViT Localisation Map", "Dense patch-level anomaly heatmap from DINOv2 ViT-S/14."),
        ],
        "fault": ("fault_insulation_breach", "Conductor Routing & Jacket Breach", "Crimping die misalignment piercing insulation or bending copper core."),
        "procedure": ("proc_crimp_align", "SOP-301 Stripping & Crimping Die Alignment", "Quarantine cable lot, realign stripping blades, and verify zero leakage on Hi-Pot bench."),
        "paraphrases": [
            "damaged outer cable sheath exposing bent internal copper strands",
            "dielectric safety failure caused by punctured wire jacket",
            "misrouted conductor bundle with insulation tear on inspection line",
        ],
        "symptoms": ["punctured jacket", "bent copper wire", "elevated leakage current", "localized ViT hotspot"],
    },
    {
        "asset": ("asset_mvtec_screw", "MVTec Fastener & Metal Nut Station", "Precision CNC-machined fasteners (screws and metal nuts) on conveyor."),
        "component": ("comp_screw_thread", "Machined Thread & Head", "Fine-pitch external screw thread and hex nut seating face."),
        "defect": ("def_thread_scratch", "Thread Side Chip & Head Scratch", "Tiny geometric chip on thread flank or gouge across fastener head."),
        "sensors": [
            ("sens_spindle_torque", "CNC Spindle Torque Monitor", "Spindle motor current tracking cutting tool dulling."),
            ("sens_clip_vl", "CLIP Vision-Language Score", "Calibrated few-shot vision-language anomaly score for fine structures."),
        ],
        "fault": ("fault_tool_wear", "CNC Threading Insert Wear", "Worn carbide insert tearing thread flanks and scratching fastener heads."),
        "procedure": ("proc_insert_swap", "SOP-302 Carbide Insert Indexing & Coolant Check", "Index or replace threading insert, verify coolant pressure, and run 5-part go/no-go gauge check."),
        "paraphrases": [
            "chipped fine fastener threads from dull machining cutter",
            "surface gouges on metal fastener head during high-speed turning",
            "microscopic thread geometry defect causing nut seating failure",
        ],
        "symptoms": ["chipped thread flank", "head surface scratch", "rising spindle torque", "calibrated VL alert"],
    },
]


def build_industrial_kg(
    seed: int = 0,
    n_incidents_per_fault: int = 30,
    backend: str = "networkx",
    **store_kwargs: Any,
) -> IndustrialCorpus:
    """Build a deterministic ORION Industrial Knowledge Graph + corpus + QA benchmark.

    Parameters
    ----------
    seed:
        Controls synthetic incident sampling, sensor noise, and query phrasing.
    n_incidents_per_fault:
        Number of historical inspection/maintenance incidents per fault mode.
    backend:
        ``"networkx"`` (default, in-memory) or ``"neo4j"`` (live Neo4j via Bolt).
    """
    from .store import create_store

    rng = random.Random(seed)
    store = create_store(backend=backend, **store_kwargs)
    if backend == "neo4j":
        store.clear()

    fault_modes: list[str] = []
    documents: list[Document] = []
    pending_nodes: list[EntityNode] = []
    pending_edges: list[RelationEdge] = []

    # 1. Insert canonical ontology nodes & causal relations
    for entry in _DOMAIN_ONTOLOGY:
        a_id, a_name, a_desc = entry["asset"]
        c_id, c_name, c_desc = entry["component"]
        d_id, d_name, d_desc = entry["defect"]
        f_id, f_name, f_desc = entry["fault"]
        p_id, p_name, p_desc = entry["procedure"]

        fault_modes.append(f_id)
        pending_nodes.extend([
            EntityNode(a_id, "Asset", a_name, a_desc, {"domain": a_id.split("_")[1]}),
            EntityNode(c_id, "Component", c_name, c_desc),
            EntityNode(d_id, "Defect", d_name, d_desc),
            EntityNode(f_id, "FaultMode", f_name, f_desc, {"fault_label": f_id}),
            EntityNode(p_id, "Procedure", p_name, p_desc, {"sop_code": p_name.split()[0]}),
        ])
        pending_edges.extend([
            RelationEdge(a_id, c_id, "HAS_COMPONENT", weight=1.0),
            RelationEdge(c_id, d_id, "EXHIBITS_DEFECT", weight=1.0),
            RelationEdge(d_id, f_id, "CAUSED_BY", weight=1.0),
            RelationEdge(f_id, p_id, "MITIGATED_BY", weight=1.0),
        ])

        sensor_ids = []
        for s_id, s_name, s_desc in entry["sensors"]:
            sensor_ids.append(s_id)
            pending_nodes.append(EntityNode(s_id, "Sensor", s_name, s_desc))
            pending_edges.extend([
                RelationEdge(c_id, s_id, "MONITORED_BY", weight=0.9),
                RelationEdge(s_id, f_id, "INDICATES_FAULT", weight=0.95),
            ])

        # Also index the canonical SOP document in the retrieval corpus
        documents.append(
            Document(
                doc_id=f"doc_{p_id}",
                title=p_name,
                text=(
                    f"{p_name}. Applies to {a_name} ({c_name}). Addresses {f_name}: {f_desc} "
                    f"Associated defect: {d_name}. Action: {p_desc}"
                ),
                linked_entities=[a_id, c_id, d_id, f_id, p_id] + sensor_ids,
                fault_mode=f_id,
                procedure_id=p_id,
                doc_type="sop",
            )
        )

    # 2. Add realistic cross-domain weak links (shared thermal/mechanical stress)
    # so the graph is a single connected industrial knowledge graph (not 6 isolated islands)
    cross_links = [
        ("sens_T50", "fault_fan_degradation", "INDICATES_FAULT", 0.35),
        ("sens_nozzle_temp", "fault_under_extrusion", "INDICATES_FAULT", 0.45),
        ("sens_rgb_patchcore", "fault_extrusion_drift", "INDICATES_FAULT", 0.55),
        ("sens_vit_aupro", "fault_tool_wear", "INDICATES_FAULT", 0.50),
        ("sens_clip_vl", "fault_insulation_breach", "INDICATES_FAULT", 0.40),
        ("sens_vib_rms", "fault_hpc_degradation", "INDICATES_FAULT", 0.40),
    ]
    for src, dst, rel, w in cross_links:
        pending_edges.append(RelationEdge(src, dst, rel, weight=w))

    # 3. Generate historical Incident nodes + linked diagnostic logs
    severities = ["low", "medium", "high", "critical"]
    for f_idx, entry in enumerate(_DOMAIN_ONTOLOGY):
        a_id, a_name, _ = entry["asset"]
        c_id, c_name, _ = entry["component"]
        d_id, d_name, _ = entry["defect"]
        f_id, f_name, _ = entry["fault"]
        p_id, p_name, p_desc = entry["procedure"]
        sensors = entry["sensors"]
        symptoms = entry["symptoms"]

        # Neighboring fault for realistic occasional sensor ambiguity (15% cross-sensor noise)
        other_entry = _DOMAIN_ONTOLOGY[(f_idx + 1) % len(_DOMAIN_ONTOLOGY)]
        other_sensor = other_entry["sensors"][0]

        for k in range(n_incidents_per_fault):
            inc_id = f"inc_{f_idx}_{k:03d}"
            sev = rng.choices(severities, weights=[0.15, 0.35, 0.35, 0.15])[0]
            rul_est = round(rng.uniform(8.0, 95.0), 1)
            vis_score = round(rng.uniform(0.55, 0.99), 3)
            chosen_sensors = rng.sample(sensors, k=min(2, len(sensors)))
            chosen_syms = rng.sample(symptoms, k=2)
            # Add occasional noisy secondary sensor from adjacent subsystem
            noisy_edge = rng.random() < 0.15

            inc_desc = (
                f"Inspection log on {a_name} ({c_name}): observed {chosen_syms[0]} and {chosen_syms[1]}. "
                f"Primary sensors: {', '.join(s[1] for s in chosen_sensors)}. "
                f"Estimated RUL={rul_est} cycles, vision score={vis_score}, severity={sev}."
            )
            pending_nodes.append(
                EntityNode(
                    node_id=inc_id,
                    node_type="Incident",
                    name=f"Incident {inc_id}",
                    description=inc_desc,
                    properties={
                        "severity": sev,
                        "rul_estimate": rul_est,
                        "vision_score": vis_score,
                        "fault_label": f_id,  # Held out from GNN input features!
                    },
                )
            )
            pending_edges.extend([
                RelationEdge(inc_id, a_id, "RECORDED_ON", weight=1.0),
                RelationEdge(inc_id, c_id, "AFFECTS_COMPONENT", weight=1.0),
                RelationEdge(inc_id, d_id, "EXHIBITS_DEFECT", weight=0.9),
                RelationEdge(inc_id, f_id, "CAUSED_BY", weight=1.0),
                RelationEdge(inc_id, p_id, "MITIGATED_BY", weight=1.0),
            ])
            linked = [inc_id, a_id, c_id, d_id, f_id, p_id]
            for s_id, _, _ in chosen_sensors:
                pending_edges.append(RelationEdge(inc_id, s_id, "OBSERVED_SENSOR", weight=0.9))
                linked.append(s_id)
            if noisy_edge:
                pending_edges.append(RelationEdge(inc_id, other_sensor[0], "OBSERVED_SENSOR", weight=0.4))

            # Every 3rd incident is archived as a searchable knowledge-base document
            if k % 3 == 0:
                doc_text = (
                    f"{inc_desc} Confirmed defect: {d_name}. Root cause: {f_name}. "
                    f"Resolved via {p_name} ({p_desc})."
                )
                documents.append(
                    Document(
                        doc_id=f"doc_{inc_id}",
                        title=f"Case {inc_id}: {c_name} ({sev})",
                        text=doc_text,
                        linked_entities=linked,
                        fault_mode=f_id,
                        procedure_id=p_id,
                        doc_type="incident",
                    )
                )

    # Flush all nodes then edges in batch (10x+ faster on Neo4j UNWIND)
    store.add_nodes(pending_nodes)
    store.add_edges(pending_edges)

    # 4. Build stratified diagnostic query benchmark (3 query regimes)
    queries: list[QueryItem] = []
    docs_by_fault: dict[str, list[str]] = {}
    for doc in documents:
        docs_by_fault.setdefault(doc.fault_mode, []).append(doc.doc_id)

    q_counter = 0
    for entry in _DOMAIN_ONTOLOGY:
        a_id, a_name, _ = entry["asset"]
        c_id, c_name, _ = entry["component"]
        d_id, d_name, _ = entry["defect"]
        f_id, f_name, _ = entry["fault"]
        p_id, p_name, _ = entry["procedure"]
        s0_id, s0_name, _ = entry["sensors"][0]
        rel_docs = docs_by_fault[f_id]
        expected_nodes = [a_id, c_id, d_id, f_id, p_id]

        # Regime A: lexical_lookup (exact sensor/component/SOP terms — favors BM25)
        for s_id, s_name, _ in entry["sensors"][:2]:
            q_counter += 1
            queries.append(
                QueryItem(
                    query_id=f"q_{q_counter:03d}",
                    query=f"Alert on {s_name} for {c_name}: which SOP mitigates {d_name}?",
                    query_type="lexical_lookup",
                    relevant_doc_ids=rel_docs,
                    target_fault_mode=f_id,
                    target_procedure_id=p_id,
                    seed_entities=[s_id, c_id, d_id],
                    expected_path_nodes=expected_nodes,
                )
            )

        # Regime B: semantic_paraphrase (domain synonyms, low keyword overlap — favors Dense)
        for para in entry["paraphrases"]:
            q_counter += 1
            queries.append(
                QueryItem(
                    query_id=f"q_{q_counter:03d}",
                    query=f"Diagnose {para} and recommend corrective maintenance.",
                    query_type="semantic_paraphrase",
                    relevant_doc_ids=rel_docs,
                    target_fault_mode=f_id,
                    target_procedure_id=p_id,
                    seed_entities=[c_id],
                    expected_path_nodes=expected_nodes,
                )
            )

        # Regime C: multi_hop_causal (starts from Asset + Sensor, asks for Procedure 3 hops away — favors KG/GNN)
        for sym in entry["symptoms"][:3]:
            q_counter += 1
            queries.append(
                QueryItem(
                    query_id=f"q_{q_counter:03d}",
                    query=f"On {a_name} with {s0_name} anomaly ({sym}), trace root cause to maintenance action.",
                    query_type="multi_hop_causal",
                    relevant_doc_ids=rel_docs,
                    target_fault_mode=f_id,
                    target_procedure_id=p_id,
                    seed_entities=[a_id, s0_id],
                    expected_path_nodes=expected_nodes,
                )
            )

        # Regime D: field_ticket_noisy (terse operator ticket mixing sensor code + paraphrase without asset/SOP names)
        q_counter += 1
        queries.append(
            QueryItem(
                query_id=f"q_{q_counter:03d}",
                query=f"URGENT line ticket: {s0_name.split()[0]} drift + {entry['paraphrases'][0]} (need fix)",
                query_type="field_ticket_noisy",
                relevant_doc_ids=rel_docs,
                target_fault_mode=f_id,
                target_procedure_id=p_id,
                seed_entities=[s0_id, c_id],
                expected_path_nodes=expected_nodes,
            )
        )

    return IndustrialCorpus(
        store=store,
        documents=documents,
        queries=queries,
        fault_modes=fault_modes,
    )
