"""Confidence-weighted multimodal decision fusion (vision + RUL + graph diagnosis)."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class DecisionFusionResult:
    priority_score: float
    urgency_level: str  # "LOW" | "MEDIUM" | "HIGH" | "CRITICAL" | "UNKNOWN"
    recommended_action: str  # "continue" | "inspect" | "schedule_maintenance" | "immediate_stop"
    weights_used: dict[str, float]
    component_risks: dict[str, float]
    rationale: str

    def to_dict(self) -> dict:
        return asdict(self)


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _validate_num(name: str, value: float | None, low: float | None = None, high: float | None = None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {type(value).__name__}")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value}")
    if low is not None and val < low:
        raise ValueError(f"{name} must be >= {low}, got {val}")
    if high is not None and val > high:
        raise ValueError(f"{name} must be <= {high}, got {val}")
    return val


def fuse_multimodal_decision(
    vision_score: float | None = None,
    vision_threshold: float = 0.5,
    rul_cycles: float | None = None,
    rul_critical_horizon: float = 50.0,
    graph_confidence: float | None = None,
    uncertainty_entropy: float | None = None,
) -> DecisionFusionResult:
    """Fuse heterogeneous anomaly, prognostic, and graph signals into a calibrated priority.

    Each available modality contributes a normalized risk in [0, 1] weighted by its
    reliability (down-weighting uncertain predictions when epistemic entropy is high).
    """
    vision_score = _validate_num("vision_score", vision_score, 0.0, 1.0)
    vision_threshold = _validate_num("vision_threshold", vision_threshold, 1e-3, 1.0) or 0.5
    rul_cycles = _validate_num("rul_cycles", rul_cycles, 0.0, None)
    rul_critical_horizon = _validate_num("rul_critical_horizon", rul_critical_horizon, 1.0, None) or 50.0
    graph_confidence = _validate_num("graph_confidence", graph_confidence, 0.0, 1.0)
    uncertainty_entropy = _validate_num("uncertainty_entropy", uncertainty_entropy, 0.0, None)

    risks: dict[str, float] = {}
    weights: dict[str, float] = {}

    if vision_score is not None:
        # Center around threshold so scores >= threshold map to >= 0.55 risk
        if vision_score >= vision_threshold:
            span = max(1.0 - vision_threshold, 1e-3)
            v_risk = 0.55 + 0.45 * _clip01((vision_score - vision_threshold) / span)
        else:
            v_risk = 0.55 * _clip01(vision_score / max(vision_threshold, 1e-3))
        risks["vision"] = round(v_risk, 4)
        weights["vision"] = 0.42

    if rul_cycles is not None:
        # Nonlinear urgency ramp as RUL approaches 0 inside the critical maintenance window
        r_clamped = max(0.0, float(rul_cycles))
        if r_clamped <= rul_critical_horizon:
            r_risk = 0.55 + 0.45 * (1.0 - r_clamped / max(rul_critical_horizon, 1.0))
        else:
            r_risk = 0.55 * max(0.0, 1.0 - (r_clamped - rul_critical_horizon) / 100.0)
        risks["rul"] = round(_clip01(r_risk), 4)
        weights["rul"] = 0.38

    if graph_confidence is not None:
        # Graph retrieval confidence measures evidence reliability, NOT equipment danger.
        ent_factor = 1.0 if uncertainty_entropy is None else max(0.35, 1.0 - 0.35 * _clip01(uncertainty_entropy / 1.8))
        retrieval_reliability = round(_clip01(graph_confidence) * ent_factor, 4)
    else:
        retrieval_reliability = None

    # Require actual condition telemetry (vision or RUL) before assigning nominal or critical verdicts.
    if not weights:
        rel_note = (
            f" (KG retrieval reliability={retrieval_reliability:.2f}, insufficient without condition telemetry)"
            if retrieval_reliability is not None
            else ""
        )
        return DecisionFusionResult(
            priority_score=0.5,
            urgency_level="UNKNOWN",
            recommended_action="inspect",
            weights_used={},
            component_risks={},
            rationale=f"Insufficient condition telemetry: no vision or RUL signals supplied{rel_note}; manual inspection required.",
        )

    total_w = sum(weights.values())
    norm_w = {k: round(v / total_w, 4) for k, v in weights.items()}
    score = sum(norm_w[k] * risks[k] for k in risks)

    # Safety floor: a severe single-modality condition signal cannot be averaged away below CRITICAL
    if (rul_cycles is not None and rul_cycles <= 15.0) or (vision_score is not None and vision_score >= 0.90):
        score = max(score, 0.82)

    score = round(_clip01(score), 4)
    if score >= 0.80:
        level, action = "CRITICAL", "immediate_stop"
    elif score >= 0.62:
        level, action = "HIGH", "schedule_maintenance"
    elif score >= 0.40:
        level, action = "MEDIUM", "inspect"
    else:
        level, action = "LOW", "continue"

    dominant = max(risks, key=lambda k: risks[k])
    rel_suffix = f"; KG retrieval reliability={retrieval_reliability:.2f}" if retrieval_reliability is not None else ""
    rationale = (
        f"Fused priority {score:.2f} ({level}) driven primarily by {dominant} "
        f"(risk={risks[dominant]:.2f}) across {len(risks)} condition modalities{rel_suffix}."
    )
    return DecisionFusionResult(
        priority_score=score,
        urgency_level=level,
        recommended_action=action,
        weights_used=norm_w,
        component_risks=risks,
        rationale=rationale,
    )
