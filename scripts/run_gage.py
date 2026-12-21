"""Measure phase: Gage R&R (ANOVA method) with the CNN classifier as the gauge.

Design (crossed, balanced):
* parts      = validation wafers: one random wafer of each of the 8 pattern classes + 2 'none' wafers (10 parts,
               AIAG default size) and, as a sensitivity check, 100 random validation wafers.
* operators  = three CNNs with the same architecture, data and recipe but different training seeds (0, 1, 2).
               Seed-to-seed spread is the classifier analogue of appraiser-to-appraiser reproducibility.
* replicates = three test-time views of the same map: identity, 90-degree rotation, horizontal flip.
               A defect pattern does not change under these views, so any change in the reading is
               measurement (repeatability) error of the gauge.
* measurement = pattern score = 1 - P(none), a continuous reading in [0, 1].
Also reported: attribute agreement of the predicted class across all 9 readings on 2000 validation wafers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from waferdmaic import cnn, gage, paths
from waferdmaic.metrics import decide
from waferdmaic.wafermap import CLASSES, PATTERNS

OPERATORS = ["doe_r32_a1_s0", "doe_r32_a1_s1", "doe_r32_a1_s2"]
VIEWS = [0, 1, 4]  # identity, rot90, horizontal flip
SEED = 11


def readings(models, maps):
    """(parts, operators, replicates) array of pattern scores and the matching predicted classes."""
    score = np.zeros((len(maps), len(models), len(VIEWS)))
    cls = np.zeros_like(score, dtype=np.int64)
    for j, m in enumerate(models):
        for k, v in enumerate(VIEWS):
            p = cnn.predict_proba(m, maps, tta=v)
            score[:, j, k] = 1.0 - p[:, -1]
            cls[:, j, k] = decide(p, 0.5)
    return score, cls


def main():
    work = paths.work_dir()
    lab = pd.read_parquet(work / "labelled.parquet", columns=["wafer_id", "label", "split"])
    maps = np.load(work / "maps32.npy")
    va = lab.index[lab["split"] == "val"].to_numpy()
    rng = np.random.default_rng(SEED)
    parts = [int(rng.choice(va[lab.loc[va, "label"].to_numpy() == c])) for c in PATTERNS]
    parts += [int(x) for x in rng.choice(va[lab.loc[va, "label"].to_numpy() == "none"], 2, replace=False)]
    models = [cnn.load(work / "models" / name / "best.pt") for name in OPERATORS]

    s10, _ = readings(models, maps[parts])
    g10 = gage.anova_gage_rr(s10)
    big = rng.choice(va, 100, replace=False)
    s100, _ = readings(models, maps[big])
    g100 = gage.anova_gage_rr(s100)
    agree_idx = rng.choice(va, 2000, replace=False)
    _, c2000 = readings(models, maps[agree_idx])
    flat = c2000.reshape(len(agree_idx), -1)
    truth = lab.loc[agree_idx, "label"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    within = np.mean([np.all(c2000[:, j, :] == c2000[:, j, :1], axis=1).mean() for j in range(len(models))])
    out = {
        "design": {
            "operators": OPERATORS,
            "replicate_views": ["identity", "rot90", "hflip"],
            "measurement": "pattern score = 1 - P(none)",
            "parts_10": [{"row": p, "wafer_id": int(lab.at[p, "wafer_id"]), "label": lab.at[p, "label"]} for p in parts],
            "seed": SEED,
        },
        "gage_10_parts": g10,
        "gage_100_parts": g100,
        "readings_10_parts": s10.tolist(),
        "attribute_agreement_2000": {
            "n_wafers": int(len(agree_idx)),
            "all_9_readings_agree": float(np.all(flat == flat[:, :1], axis=1).mean()),
            "within_operator_agree_mean": float(within),
            "all_9_agree_and_correct": float(np.all(flat == truth[:, None], axis=1).mean()),
        },
    }
    paths.write_json("gage_rr.json", out)
    for name, g in (("10 parts", g10), ("100 parts", g100)):
        print(name, "GRR %%StudyVar %.1f  repeat %.1f  reprod %.1f  ndc %s  pooled %s" % (
            g["pct_study_var"]["Total Gage R&R"], g["pct_study_var"]["Repeatability"],
            g["pct_study_var"]["Reproducibility"], g["ndc"], g["interaction_pooled"]))
    print(out["attribute_agreement_2000"])


if __name__ == "__main__":
    main()
