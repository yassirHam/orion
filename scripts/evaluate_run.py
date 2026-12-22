"""Produce a portable evaluation receipt from an ORION run without retraining."""
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np


def baseline(rows, seed):
    """Stratified bootstrap with a fixed validation-selected operating point."""
    from sklearn.metrics import roc_auc_score

    if not rows or len({r["path"] for r in rows}) != len(rows):
        raise ValueError("Expected unique held-out examples")
    y, pred = (np.array([int(r[k]) for r in rows]) for k in ("y_true", "y_pred"))
    score = np.array([float(r["score_defective"]) for r in rows])
    if set(y) != {0, 1} or not set(pred) <= {0, 1} or not np.all((0 <= score) & (score <= 1)):
        raise ValueError("Need both binary classes, binary predictions and probabilities")
    rng = np.random.default_rng(seed)
    good, bad = (np.where(y == i)[0] for i in range(2))
    tp = pred[rng.choice(bad, (2000, len(bad)))].sum(axis=1)
    fp = pred[rng.choice(good, (2000, len(good)))].sum(axis=1)
    low, high = np.quantile(2 * tp / (len(bad) + tp + fp), [.025, .975])
    tp_count = int(pred[bad].sum())
    result = dict(auroc=float(roc_auc_score(y, score)), samples=len(y),
                  defect_f1=2 * tp_count / (len(bad) + int(pred.sum())),
                  f1_low=float(low), f1_high=float(high),
                  brier=float(np.mean((score - y) ** 2)),
                  false_alarm_rate=float(pred[good].mean()))
    for kind in sorted({rows[i]["defect_type"] for i in bad}):
        idx = [i for i in bad if rows[i]["defect_type"] == kind]
        result[f"recall.{kind}"] = float(pred[idx].mean())
        result[f"support.{kind}"] = len(idx)
    return result


def evaluate(run):
    manifest = json.loads((run / "manifest.json").read_text())
    if (run / "predictions.csv").exists():
        with (run / "predictions.csv").open(newline="") as f:
            metrics = baseline(list(csv.DictReader(f)), manifest["seed"])
        if metrics["samples"] != manifest["dataset"]["split_sizes"]["test"]:
            raise ValueError("Incomplete prediction export")
    else:
        summary = json.loads((run / "summary.json").read_text())
        metrics = {}
        for key, stat in summary["mean"].items():
            if stat["mean"] is None:
                raise ValueError(f"Undefined metric {key}")
            metrics[key] = stat["mean"]
            if stat.get("n") is not None:
                metrics[key + ".n"] = stat["n"]
    if not metrics or not all(math.isfinite(x) for x in metrics.values()):
        raise ValueError("Empty or non-finite evaluation")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    output = json.dumps(evaluate(args.run), indent=2, sort_keys=True, allow_nan=False)
    (args.run / "evaluation.json").write_text(output + "\n")
    print(output)
