"""Shared experiment plumbing: run folders, manifests, aggregation, tables.

Every experiment script writes ``runs/<timestamp>_<experiment>_<confighash>/``
with ``config.yaml``, ``manifest.json`` (git commit, hardware, dataset hashes,
timings), per-category/per-seed ``metrics.json`` and an aggregated
``summary.json`` + ``summary.md`` (mean ± std over seeds). The same config
file always produces the same hash, so reruns are easy to match.
"""
from __future__ import annotations

import datetime as dt
import json
import statistics
from pathlib import Path
from typing import Any, Iterable

import yaml

from .reproducibility import config_hash, git_commit, hardware_info


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def create_run_dir(cfg: dict, base: str | None = None) -> Path:
    ts = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    name = f"{ts}_{cfg.get('experiment', 'run')}_{config_hash(cfg)}"
    run_dir = Path(base or cfg.get("output", {}).get("dir", "runs")) / name
    run_dir.mkdir(parents=True, exist_ok=False)
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return run_dir


def base_manifest(cfg: dict) -> dict:
    return {
        "experiment": cfg.get("experiment"),
        "config_hash": config_hash(cfg),
        "started": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "hardware": hardware_info(),
    }


def write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def _json_default(o: Any):
    try:
        import numpy as np

        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
    except ImportError:  # pragma: no cover
        pass
    return str(o)


def mean_std(values: Iterable[float | None]) -> dict:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    return {
        "mean": statistics.fmean(vals),
        "std": statistics.stdev(vals) if len(vals) > 1 else 0.0,
        "n": len(vals),
    }


def get_path(d: dict, dotted: str):
    cur: Any = d
    for part in dotted.split("."):
        if cur is None:
            return None
        cur = cur.get(part) if isinstance(cur, dict) else None
    return cur


def aggregate(per_cat_seed: dict[str, list[dict]], keys: list[str]) -> dict:
    """{category: [metrics per seed]} -> {category: {key: mean/std}, "mean": {...}}.

    The cross-category "mean" row averages the per-category means (each
    category weighted equally, the MVTec convention); its std is the mean of
    per-category seed stds (i.e. seed variability, not category spread).
    """
    out: dict[str, dict] = {}
    for cat, runs in per_cat_seed.items():
        out[cat] = {k: mean_std(get_path(r, k) for r in runs) for k in keys}
    cats = [c for c in out]
    overall = {}
    for k in keys:
        means = [out[c][k]["mean"] for c in cats if out[c][k]["mean"] is not None]
        stds = [out[c][k]["std"] for c in cats if out[c][k]["std"] is not None]
        overall[k] = {
            "mean": statistics.fmean(means) if means else None,
            "std": statistics.fmean(stds) if stds else None,
            "n": len(means),
        }
    out["mean"] = overall
    return out


def markdown_table(summary: dict, keys: list[str], labels: list[str] | None = None,
                   pct: bool = True, raw_keys: set[str] | None = None, index_name: str = "category") -> str:
    """Markdown table of mean +- std. ``pct`` formats as percentages, except
    for keys in ``raw_keys`` (counts, milliseconds, ...) which are printed as-is."""
    labels = labels or keys
    raw_keys = raw_keys or set()
    head = f"| {index_name} | " + " | ".join(labels) + " |"
    sep = "|---|" + "|".join("---:" for _ in keys) + "|"
    rows = [head, sep]
    for cat, vals in summary.items():
        cells = []
        for k in keys:
            m, s = vals[k]["mean"], vals[k]["std"]
            if m is None:
                cells.append("n/a")
            elif pct and k not in raw_keys:
                cells.append(f"{100 * m:.1f} ± {100 * s:.1f}")
            else:
                cells.append(f"{m:.3g} ± {s:.2g}")
        name = f"**{cat}**" if cat == "mean" else cat
        rows.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(rows)
