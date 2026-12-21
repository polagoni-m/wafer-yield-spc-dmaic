"""Sensitivity check: does the wafer-level random split leak lot information into the test result?

The main split (scripts/prepare_wm811k.py) is stratified by class at wafer level, so wafers of one lot
land in train, val and test alike, and defect patterns repeat within a lot. This script
1. measures that overlap for the main split, and
2. repeats the classifier comparison on a lot-grouped 70/15/15 split (StratifiedGroupKFold, 20 folds:
   14 train / 3 val / 3 test, no lot in two splits) with the same recipe as the final model:
   rules re-tuned on the lot-grouped train split; CNN with 32 px maps, no augmentation, 'none' cap 20,000,
   10 epochs, seed 0, epoch picked on lot-grouped validation, decision threshold 0.8 from the DOE.
The lot-grouped test split is read only to report this check; nothing is tuned on it.
Writes results/lot_split_check.json. Needs torch (requirements-train.txt); ~30 min on CPU.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from waferdmaic import cnn, paths, rules
from waferdmaic.metrics import decide, report
from waferdmaic.wafermap import CLASS_TO_ID

SEED = 2026
NONE_CAP = 20000
THRESHOLD = 0.8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    work = paths.work_dir()
    lab = pd.read_parquet(work / "labelled.parquet")
    lots = pd.read_parquet(work / "wafers.parquet", columns=["wafer_id", "lot_name"])
    lab = lab.merge(lots, on="wafer_id", how="left")
    y = lab["label"].map(CLASS_TO_ID).to_numpy()

    # 1. lot overlap of the main (wafer-level) split
    main_lots = {s: set(lab.loc[lab["split"] == s, "lot_name"]) for s in ("train", "val", "test")}
    te_main = lab[lab["split"] == "test"]
    train_labels = lab[lab["split"] == "train"].groupby("lot_name")["label"].apply(set)
    pat = te_main[te_main["label"] != "none"]
    same = pat.apply(lambda r: r["label"] in train_labels.get(r["lot_name"], set()), axis=1)
    overlap = {
        "test_wafers_from_lots_also_in_train": float(te_main["lot_name"].isin(main_lots["train"]).mean()),
        "pattern_test_wafers_with_same_label_train_wafer_in_lot": float(same.mean()),
        "test_lots_also_in_train": int(len(main_lots["test"] & main_lots["train"])),
        "test_lots": int(len(main_lots["test"])),
    }

    # 2. lot-grouped split
    fold = np.empty(len(lab), int)
    sgk = StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=SEED)
    for k, (_, idx) in enumerate(sgk.split(np.zeros(len(lab)), y, groups=lab["lot_name"])):
        fold[idx] = k
    split = np.where(fold < 14, "train", np.where(fold < 17, "val", "test"))
    g = {s: set(lab.loc[split == s, "lot_name"]) for s in ("train", "val", "test")}
    assert not (g["train"] & g["val"]) and not (g["train"] & g["test"]) and not (g["val"] & g["test"])
    tr, va, te = (np.flatnonzero(split == s) for s in ("train", "val", "test"))

    th, _ = rules.tune(lab.iloc[tr], y[tr])
    rules_rep = report(y[te], rules.predict(lab.iloc[te], th))

    is_none = lab["label"].to_numpy() == "none"
    keep = np.random.default_rng(1234).choice(tr[is_none[tr]], min(NONE_CAP, int(is_none[tr].sum())), replace=False)
    tr_cnn = np.sort(np.concatenate([tr[~is_none[tr]], keep]))
    maps = np.load(work / "maps32.npy")
    out_dir = work / "models" / "lot_split"
    state = cnn.train(maps, y, tr_cnn, va, out_dir, seed=0, epochs=10, augment=False, weighted=True, threads=a.threads)
    model = cnn.load(out_dir / "best.pt")
    pv = cnn.predict_proba(model, maps[va])
    pt = cnn.predict_proba(model, maps[te])
    cnn_rep = report(y[te], decide(pt, THRESHOLD))

    out = {
        "main_split_lot_overlap": overlap,
        "lot_grouped_split": {
            "method": "StratifiedGroupKFold(20, shuffle, seed 2026) by lot name: folds 0-13 train, 14-16 val, 17-19 test",
            "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)),
            "lots": {s: int(len(v)) for s, v in g.items()},
            "class_counts_test": {c: int(v) for c, v in lab.loc[te, "label"].value_counts().items()},
        },
        "cnn_best_epoch": int(state["best_epoch"]),
        "cnn_val_macro_f1_threshold_0.5": report(y[va], decide(pv, 0.5))["macro_f1"],
        "cnn_val_macro_f1_threshold_0.8": report(y[va], decide(pv, THRESHOLD))["macro_f1"],
        "cnn_test": cnn_rep,
        "cnn_test_argmax_macro_f1": report(y[te], pt.argmax(1))["macro_f1"],
        "rules_test": rules_rep,
    }
    paths.write_json("lot_split_check.json", out)
    print("lot-grouped test: CNN macro-F1 %.4f, rules %.4f" % (cnn_rep["macro_f1"], rules_rep["macro_f1"]))
    print(overlap)


if __name__ == "__main__":
    main()
