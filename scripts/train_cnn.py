"""Train one CNN configuration (checkpointed, resumable) and save validation probabilities.

Example: python scripts/train_cnn.py --name main --res 32 --aug 1 --seed 0 --epochs 12
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from waferdmaic import cnn, paths
from waferdmaic.metrics import decide, report
from waferdmaic.wafermap import CLASS_TO_ID


def subsample_none(lab: pd.DataFrame, idx: np.ndarray, cap: int | None, seed: int) -> np.ndarray:
    """Keep every pattern wafer and at most ``cap`` 'none' wafers (seeded); cap=None keeps all."""
    if cap is None:
        return idx
    none = idx[lab["label"].to_numpy()[idx] == "none"]
    rest = idx[lab["label"].to_numpy()[idx] != "none"]
    keep = np.random.default_rng(seed).choice(none, min(cap, len(none)), replace=False)
    return np.sort(np.concatenate([rest, keep]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--res", type=int, default=32)
    ap.add_argument("--aug", type=int, default=1)
    ap.add_argument("--weighted", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--none-cap", type=int, default=None, help="max 'none' wafers in the training set")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--from-doe", action="store_true", help="take resolution / augmentation from results/doe.json best cell")
    a = ap.parse_args(argv)
    if a.from_doe:
        best = paths.read_json("doe.json")["best_cell"]
        a.res, a.aug = int(best["B_resolution"]), int(best["C_augmentation"])

    work = paths.work_dir()
    lab = pd.read_parquet(work / "labelled.parquet", columns=["wafer_id", "label", "split"])
    maps = np.load(work / f"maps{a.res}.npy")
    y = lab["label"].map(CLASS_TO_ID).to_numpy()
    tr = np.flatnonzero((lab["split"] == "train").to_numpy())
    va = np.flatnonzero((lab["split"] == "val").to_numpy())
    tr = subsample_none(lab, tr, a.none_cap, seed=1234)  # same training subset for every seed / config
    out_dir = work / "models" / a.name
    state = cnn.train(maps, y, tr, va, out_dir, seed=a.seed, epochs=a.epochs, augment=bool(a.aug),
                      weighted=bool(a.weighted), threads=a.threads)
    model = cnn.load(out_dir / "best.pt")
    proba = cnn.predict_proba(model, maps[va])
    np.save(out_dir / "val_proba.npy", proba)
    rep = report(y[va], decide(proba, 0.5))
    summary = {"config": vars(a), "n_train": int(len(tr)), "best_epoch": state["best_epoch"], "history": state["history"],
               "val_threshold_0.5": rep}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{a.name}: best epoch {state['best_epoch']} val macro-F1 (t=0.5) {rep['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
