"""Load the analysed WM-811K wafers, the test-split classifier results and the SYNTHETIC tool events
into PostgreSQL (DATABASE_URL). Schema: db/schema.sql (recreated on every load)."""
from __future__ import annotations

import time

import pandas as pd

from waferdmaic import db, paths
from waferdmaic.oee import generate

USABLE_AREA_CM2 = paths.read_json("yield_models.json")["assumptions"]["usable_area_cm2"]


def frames(work):
    w = pd.read_parquet(work / "wafers.parquet")
    lab = pd.read_parquet(work / "labelled.parquet", columns=["wafer_id", "split"])
    w = w.merge(lab, on="wafer_id", how="left")
    lots = w.groupby("lot_id").agg(lot_name=("lot_name", "first"), die_count=("die_size", "max")).reset_index()
    wafers = pd.DataFrame({
        "wafer_id": w["wafer_id"], "lot_id": w["lot_id"], "wafer_index": w["wafer_index"],
        "die_count": w["n_dies"], "fail_count": w["n_fail"], "die_area_cm2": USABLE_AREA_CM2 / w["n_dies"],
        "true_label": w["label"], "split": w["split"],
    })
    test_cfg = paths.read_json("test_metrics.json")["frozen_config"]
    cfg = test_cfg["cnn_config"]
    recipes = pd.DataFrame([
        {"name": "rules-v1", "classifier": "rules", "map_resolution": None, "decision_threshold": None,
         "augmentation": None, "notes": "radial/angular density + cluster geometry thresholds (results/rules_val.json)"},
        {"name": "cnn-final", "classifier": "cnn", "map_resolution": cfg["res"],
         "decision_threshold": test_cfg["decision_threshold"], "augmentation": bool(cfg["aug"]),
         "notes": "small CNN, recipe chosen by the 2^3 DOE (results/doe.json)"},
    ])
    pred = pd.read_parquet(work / "test_predictions.parquet")
    results = pd.concat([
        pd.DataFrame({"wafer_id": pred["wafer_id"], "recipe": "rules-v1", "predicted_class": pred["rules_pred"], "pattern_score": None}),
        pd.DataFrame({"wafer_id": pred["wafer_id"], "recipe": "cnn-final", "predicted_class": pred["cnn_pred"],
                      "pattern_score": pred["cnn_pattern_score"].clip(0, 1)}),
    ], ignore_index=True)
    events = pd.read_csv(paths.REPO / "data" / "synthetic" / "tool_events.csv", parse_dates=["start_ts", "end_ts"])
    return lots, wafers, recipes, results, events


def main():
    t0 = time.time()
    lots, wafers, recipes, results, events = frames(paths.work_dir())
    with db.connect() as conn:
        db.apply_schema(conn)
        n = db.load(conn, lots=lots, wafers=wafers, recipes=recipes, results=results, events=events)
    print(n, f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
