"""Validation-only hyper-parameter selection for the RUL models (O5.4).

Selection uses FD001, seed 0 and the RMSE on held-out *validation engines*.
The test split is never evaluated here (``test`` RMSE is not even computed),
so the final test numbers in run_rul.py are not tuned on test data.

Grid per model: training schedule x learning rate (+ pooling for the
Transformer). The winner per model is written to tuning.json and copied into
configs/m2_rul_cmapss.yaml by hand (reviewed change).

    python -m scripts.tune_rul --config configs/m2_rul_cmapss.yaml
"""
from __future__ import annotations

import argparse
import copy
import itertools
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from orion.experiment import base_manifest, create_run_dir, load_config, write_json  # noqa: E402
from orion.timeseries.cmapss import load_cmapss  # noqa: E402
from scripts.run_rul import train_model  # noqa: E402

GRID = {
    "schedule": [
        {"schedule": "plateau", "max_epochs": 80, "patience": 15, "lr_patience": 5},
        {"schedule": "cosine", "max_epochs": 50, "patience": 50, "warmup_epochs": 3},
    ],
    "lr": [1e-3, 3e-4],
}
MODEL_EXTRA = {"transformer": [{"pool": "mean"}, {"pool": "last"}]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--subset", default="FD001")
    ap.add_argument("--models", nargs="*")
    args = ap.parse_args()
    base = load_config(args.config)
    base["experiment"] = "m2_rul_tuning"
    base.pop("train_overrides", None)   # the grid must not be overridden by the previous selection
    torch.set_num_threads(base.get("threads", 4))
    run_dir = create_run_dir(base)
    data = load_cmapss(base["dataset"]["root"], args.subset, base["dataset"]["window"],
                       base["dataset"]["rul_cap"], base["dataset"]["val_fraction"], seed=0)
    results, best = [], {}
    for name in args.models or base["model_names"]:
        for sched, lr, extra in itertools.product(GRID["schedule"], GRID["lr"], MODEL_EXTRA.get(name, [{}])):
            cfg = copy.deepcopy(base)
            cfg["train"].update(sched)
            cfg["train"]["lr"] = lr
            cfg["models"][name] = {**cfg["models"].get(name, {}), **extra}
            t0 = time.perf_counter()
            _, info = train_model(name, data, cfg, seed=0)
            rec = {"model": name, "schedule": sched["schedule"], "lr": lr, **extra,
                   "val_rmse": info["best_val_rmse"], "epochs": info["epochs_run"],
                   "seconds": round(time.perf_counter() - t0, 1)}
            results.append(rec)
            print(f"[tune] {name:11s} {sched['schedule']:7s} lr={lr:g} {extra} val={rec['val_rmse']:.2f} "
                  f"epochs={rec['epochs']} {rec['seconds']}s", flush=True)
            if name not in best or rec["val_rmse"] < best[name]["val_rmse"]:
                best[name] = rec
            write_json(run_dir / "tuning.json", {"subset": args.subset, "results": results, "best": best})
    m = base_manifest(base)
    write_json(run_dir / "manifest.json", m)
    print("\nbest by validation RMSE:", {k: (v["schedule"], v["lr"], v.get("pool"), round(v["val_rmse"], 2))
                                         for k, v in best.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
