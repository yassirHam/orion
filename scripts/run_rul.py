"""ORION Month-2 experiment: RUL prediction on C-MAPSS (LSTM vs TCN vs Transformer).

Per subset and seed: train on training units, early-stop on held-out
*validation units* (RMSE), restore the best epoch, evaluate the official
test protocol (last window of each test engine vs RUL_FDxxx.txt): RMSE and
PHM08 score. A ridge regression on the flattened window is the sanity
baseline; a deep model that does not beat it is not worth its cost.

Usage:
    python -m scripts.run_rul --config configs/m2_rul_cmapss.yaml
"""
from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from orion.experiment import (  # noqa: E402
    aggregate, base_manifest, create_run_dir, load_config, markdown_table, write_json,
)
from orion.reproducibility import set_seed  # noqa: E402
from orion.timeseries.cmapss import load_cmapss, phm08_score, rmse  # noqa: E402
from orion.timeseries.models import build_rul_model  # noqa: E402


@torch.no_grad()
def predict(model, x: np.ndarray, bs: int = 2048) -> np.ndarray:
    """RUL in cycles. Models are trained on RUL / target_scale (see train_model)."""
    model.eval()
    scale = float(getattr(model, "target_scale", 1.0))
    return scale * np.concatenate([model(torch.from_numpy(x[i:i + bs])).numpy() for i in range(0, len(x), bs)])


def train_model(name: str, data, cfg: dict, seed: int) -> tuple[torch.nn.Module, dict]:
    set_seed(seed)
    tcfg = {**cfg["train"], **cfg.get("train_overrides", {}).get(name, {})}
    model = build_rul_model(name, data.train.x.shape[-1], data.train.x.shape[1], **cfg["models"].get(name, {}))
    # Regress RUL / cap in [0, 1] instead of raw cycles: with raw targets a
    # zero-initialised head must first learn a bias of ~70 cycles, which made
    # convergence depend strongly on the learning rate (LSTM, lr 3e-4: val RMSE
    # 28.9 after 80 epochs). The scale is stored on the model for inference.
    model.target_scale = float(cfg["dataset"]["rul_cap"])
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(TensorDataset(torch.from_numpy(data.train.x), torch.from_numpy(data.train.y)),
                    batch_size=tcfg["batch_size"], shuffle=True, generator=g)
    if tcfg.get("schedule", "plateau") == "cosine":
        # linear warm-up (stabilises attention models) then cosine decay to 5 % of lr
        steps = tcfg["max_epochs"] * len(dl)
        warm = max(1, int(tcfg.get("warmup_epochs", 3) * len(dl)))
        lam = lambda s: (s + 1) / warm if s < warm else 0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * (s - warm) / max(1, steps - warm)))  # noqa: E731
        step_sched, sched = torch.optim.lr_scheduler.LambdaLR(opt, lam), None
    else:
        step_sched = None
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=tcfg["lr_patience"])
    best, best_state, bad, history = float("inf"), None, 0, []
    loss_fn = torch.nn.MSELoss()
    t0 = time.perf_counter()
    for epoch in range(tcfg["max_epochs"]):
        model.train()
        tot = 0.0
        for xb, yb in dl:
            opt.zero_grad()
            loss = loss_fn(model(xb), yb / model.target_scale)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step_sched is not None:
                step_sched.step()
            tot += loss.item() * len(xb)
        val = rmse(data.val.y, predict(model, data.val.x))
        if sched is not None:
            sched.step(val)
        history.append({"epoch": epoch, "train_rmse": float(model.target_scale * np.sqrt(tot / len(dl.dataset))),
                        "val_rmse": val})
        if val < best - 1e-3:
            best, best_state, bad = val, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= tcfg["patience"]:
                break
    model.load_state_dict(best_state)
    info = {"epochs_run": len(history), "best_val_rmse": best, "train_seconds": round(time.perf_counter() - t0, 1),
            "params": sum(p.numel() for p in model.parameters()), "history": history}
    return model, info


def ridge(data, alpha: float) -> dict:
    from sklearn.linear_model import Ridge

    flat = lambda s: s.x.reshape(len(s.x), -1)  # noqa: E731
    m = Ridge(alpha=alpha).fit(flat(data.train), data.train.y)
    p = np.clip(m.predict(flat(data.test)), 0, None)
    return {"test_rmse": rmse(data.test.y, p), "test_phm08": phm08_score(data.test.y, p),
            "val_rmse": rmse(data.val.y, m.predict(flat(data.val)))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--subsets", nargs="*")
    ap.add_argument("--models", nargs="*")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.subsets:
        cfg["dataset"]["subsets"] = args.subsets
    if args.models:
        cfg["model_names"] = args.models
    torch.set_num_threads(cfg.get("threads", 4))
    run_dir = create_run_dir(cfg)
    manifest = base_manifest(cfg)
    manifest["subsets"] = {}
    results: dict[str, list[dict]] = {}
    t_all = time.perf_counter()
    for subset in cfg["dataset"]["subsets"]:
        runs = []
        for seed in cfg["seeds"]:
            data = load_cmapss(cfg["dataset"]["root"], subset, cfg["dataset"]["window"],
                               cfg["dataset"]["rul_cap"], cfg["dataset"]["val_fraction"], seed=seed)
            rec = {"subset": subset, "seed": seed, "ridge": ridge(data, cfg["ridge_alpha"])}
            for name in cfg["model_names"]:
                model, info = train_model(name, data, cfg, seed)
                p = np.clip(predict(model, data.test.x), 0, None)
                rec[name] = {"test_rmse": rmse(data.test.y, p), "test_phm08": phm08_score(data.test.y, p),
                             **{k: v for k, v in info.items() if k != "history"}}
                write_json(run_dir / subset / f"seed_{seed}" / f"{name}_history.json", info["history"])
                if seed == cfg["seeds"][0]:
                    torch.save(model.state_dict(), run_dir / subset / f"{name}_seed{seed}.pt")
                    np.savez_compressed(run_dir / subset / f"{name}_seed{seed}_test.npz", y=data.test.y, p=p,
                                        unit=data.test.unit)
                print(f"[{subset}] seed={seed} {name:11s} RMSE={rec[name]['test_rmse']:.2f} "
                      f"PHM08={rec[name]['test_phm08']:.0f} val={info['best_val_rmse']:.2f} "
                      f"epochs={info['epochs_run']} {info['train_seconds']}s", flush=True)
            print(f"[{subset}] seed={seed} ridge       RMSE={rec['ridge']['test_rmse']:.2f}", flush=True)
            write_json(run_dir / subset / f"seed_{seed}" / "metrics.json", rec)
            runs.append(rec)
        results[subset] = runs
        manifest["subsets"][subset] = {
            "features": data.feature_names, "n_features": len(data.feature_names),
            "train_windows": int(len(data.train.y)), "val_windows": int(len(data.val.y)),
            "train_units": int(len(set(data.train.unit))), "val_units": int(len(set(data.val.unit))),
            "test_engines": int(len(data.test.y)),
        }
        names = ["ridge"] + cfg["model_names"]
        summary = aggregate(results, [f"{n}.test_rmse" for n in names] + [f"{n}.test_phm08" for n in names])
        write_json(run_dir / "summary.json", summary)
    manifest["total_seconds"] = round(time.perf_counter() - t_all, 1)
    write_json(run_dir / "manifest.json", manifest)
    names = ["ridge"] + cfg["model_names"]
    md = [f"# {cfg['experiment']}\n", f"Test RMSE (cycles, lower is better), mean +- std over seeds {cfg['seeds']}.\n",
          markdown_table(summary, [f"{n}.test_rmse" for n in names], names, pct=False),
          "\nPHM08 score (lower is better).\n",
          markdown_table(summary, [f"{n}.test_phm08" for n in names], names, pct=False)]
    (run_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
