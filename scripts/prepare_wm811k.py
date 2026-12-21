"""Step 1: read WM811K.pkl once and write compact intermediates to $WAFER_WORK.

Outputs (WAFER_WORK, not committed): wafers.parquet, windows.npy, labelled.parquet,
maps32.npy, maps48.npy.  Committed: results/data_summary.json and the small real-map fixture
tests/fixtures/wm811k_sample.npz (redistribution allowed by the dataset terms, see NOTICE).
"""
from __future__ import annotations

import hashlib
import re
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from waferdmaic import paths
from waferdmaic.wafermap import CLASSES, FEATURE_NAMES, clean_label, die_counts, features, resample, window_counts

SPLIT_SEED = 2026
SIZES = (32, 48)


def _basic(chunk):
    out = []
    for m in chunk:
        nd, nf = die_counts(m)
        out.append((m.shape[0], m.shape[1], nd, nf, window_counts(m)))
    return out


def _labelled(chunk):
    out = []
    for m in chunk:
        out.append((features(m), [(resample(m, s) * 255).round().astype(np.uint8) for s in SIZES]))
    return out


def _chunks(seq, n):
    for i in range(0, len(seq), n):
        yield seq[i : i + n]


def sha256(p, bs=1 << 24):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while b := f.read(bs):
            h.update(b)
    return h.hexdigest()


def lot_number(name: str) -> int:
    m = re.search(r"(\d+)", str(name))
    return int(m.group(1)) if m else -1


def main():
    t0 = time.time()
    pkl = paths.wm811k_pickle()
    work = paths.work_dir()
    print("reading", pkl.name, flush=True)
    df = pd.read_pickle(pkl)
    print(f"loaded {len(df)} rows in {time.time()-t0:.0f}s", flush=True)
    maps = df["waferMap"].tolist()

    with Pool(10) as pool:
        basic = [r for part in pool.imap(_basic, _chunks(maps, 4000)) for r in part]
    print(f"basic stats done {time.time()-t0:.0f}s", flush=True)

    labels = [clean_label(v) for v in df["failureType"].values]
    orig = [clean_label(v) for v in df["trainTestLabel"].values]
    w = pd.DataFrame(
        {
            "wafer_id": np.arange(len(df), dtype=np.int64),
            "lot_name": df["lotName"].astype(str).values,
            "lot_id": [lot_number(x) for x in df["lotName"].values],
            "wafer_index": df["waferIndex"].astype(int).values,
            "die_size": df["dieSize"].astype(int).values,
            "n_rows": [b[0] for b in basic],
            "n_cols": [b[1] for b in basic],
            "n_dies": [b[2] for b in basic],
            "n_fail": [b[3] for b in basic],
            "label": labels,
            "orig_split": orig,
        }
    )
    w.to_parquet(work / "wafers.parquet", index=False)
    np.save(work / "windows.npy", np.stack([b[4] for b in basic]).astype(np.int32))

    lab_idx = np.flatnonzero(w["label"].notna().values)
    lab_maps = [maps[i] for i in lab_idx]
    with Pool(10) as pool:
        res = [r for part in pool.imap(_labelled, _chunks(lab_maps, 2000)) for r in part]
    print(f"features + resampling done {time.time()-t0:.0f}s", flush=True)
    feats = np.stack([r[0] for r in res])
    for k, s in enumerate(SIZES):
        np.save(work / f"maps{s}.npy", np.stack([r[1][k] for r in res]))

    lab = pd.DataFrame(feats, columns=FEATURE_NAMES)
    lab.insert(0, "label", w["label"].values[lab_idx])
    lab.insert(0, "wafer_id", lab_idx)
    idx = np.arange(len(lab))
    tr, rest = train_test_split(idx, test_size=0.30, stratify=lab["label"], random_state=SPLIT_SEED)
    va, te = train_test_split(rest, test_size=0.50, stratify=lab["label"].values[rest], random_state=SPLIT_SEED)
    split = np.empty(len(lab), dtype=object)
    split[tr], split[va], split[te] = "train", "val", "test"
    lab["split"] = split
    lab.to_parquet(work / "labelled.parquet", index=False)

    # small committed fixture of real maps: 3 per class from the training split
    rng = np.random.default_rng(0)
    fx = {}
    meta = []
    for c in CLASSES:
        cand = lab.index[(lab["label"] == c) & (lab["split"] == "train")].to_numpy()
        for j, i in enumerate(rng.choice(cand, 3, replace=False)):
            wid = int(lab.at[i, "wafer_id"])
            fx[f"map_{c}_{j}"] = maps[wid]
            meta.append((c, wid))
    np.savez_compressed(paths.REPO / "tests" / "fixtures" / "wm811k_sample.npz", **fx)

    counts = lab.groupby(["split", "label"]).size().unstack(0).fillna(0).astype(int)
    summary = {
        "source_file": pkl.name,
        "source_sha256": sha256(pkl),
        "n_wafers": int(len(w)),
        "n_lots": int(w["lot_name"].nunique()),
        "n_labelled": int(len(lab)),
        "n_unlabelled": int(len(w) - len(lab)),
        "n_products_by_die_count": int(w["die_size"].nunique()),
        "die_size_equals_die_count_frac": float((w["die_size"] == w["n_dies"]).mean()),
        "dies_per_wafer_min": int(w["n_dies"].min()),
        "dies_per_wafer_median": float(w["n_dies"].median()),
        "dies_per_wafer_max": int(w["n_dies"].max()),
        "overall_die_yield": float(1 - w["n_fail"].sum() / w["n_dies"].sum()),
        "split_seed": SPLIT_SEED,
        "split_fractions": {"train": 0.70, "val": 0.15, "test": 0.15},
        "class_counts": {s: {c: int(counts.at[c, s]) for c in CLASSES} for s in ("train", "val", "test")},
        "class_counts_total": {c: int((lab["label"] == c).sum()) for c in CLASSES},
        "fixture_wafer_ids": meta,
    }
    paths.write_json("data_summary.json", summary)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    sys.exit(main())
