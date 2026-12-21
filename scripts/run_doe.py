"""Improve phase: 2^3 full-factorial DOE on the inspection recipe, response = validation macro-F1.

Factors (coded -1 / +1):
  A  decision threshold on the pattern score 1 - P(none):   0.5 / 0.8
  B  map resolution fed to the CNN:                         32 / 48 pixels
  C  dihedral augmentation during training:                 off / on
Replicates: 2 training seeds per (B, C) cell (8 trained CNNs, reduced training set: all pattern wafers +
20,000 'none' wafers, 6 epochs). Factor A is applied to the saved validation probabilities of each trained
model, so the two A levels share a model: A is a post-processing factor and its replicate errors are not
independent of B and C. The ANOVA p-values are therefore approximate.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from waferdmaic import doe, paths  # noqa: E402
from waferdmaic.metrics import decide, report  # noqa: E402
from waferdmaic.wafermap import CLASS_TO_ID  # noqa: E402

LEVELS = {"A_threshold": (0.5, 0.8), "B_resolution": (32, 48), "C_augmentation": (0, 1)}
SEEDS = (0, 1)


def main():
    work = paths.work_dir()
    lab = pd.read_parquet(work / "labelled.parquet", columns=["label", "split"])
    yv = lab.loc[lab["split"] == "val", "label"].map(CLASS_TO_ID).to_numpy()
    design = doe.full_factorial(3)
    names = list(LEVELS)
    y = np.zeros((len(design), len(SEEDS)))
    runs = []
    for i, row in enumerate(design):
        t, res, aug = (LEVELS[n][(v + 1) // 2] for n, v in zip(names, row))
        for j, s in enumerate(SEEDS):
            name = f"doe_r{res}_a{aug}_s{s}"
            proba = np.load(work / "models" / name / "val_proba.npy")
            f1 = report(yv, decide(proba, t))["macro_f1"]
            y[i, j] = f1
            summ = json.loads((work / "models" / name / "summary.json").read_text())
            runs.append({"run": i + 1, "threshold": t, "resolution": res, "augmentation": aug, "seed": s, "model": name,
                         "val_macro_f1": f1, "best_epoch": summ["best_epoch"], "n_train": summ["n_train"]})
    res = doe.analyze(design, y, names=["A", "B", "C"])
    best_i = int(np.argmax(y.mean(axis=1)))
    best = {n: LEVELS[n][(v + 1) // 2] for n, v in zip(names, design[best_i])}
    out = {
        "factors": {n: list(v) for n, v in LEVELS.items()},
        "design_coded": design.tolist(),
        "response": "validation macro-F1",
        "replicates": "training seeds 0 and 1",
        "training_none_cap": json.loads((work / "models" / runs[0]["model"] / "summary.json").read_text())["config"]["none_cap"],
        "training_epochs": json.loads((work / "models" / runs[0]["model"] / "summary.json").read_text())["config"]["epochs"],
        "y": y.tolist(),
        "runs": runs,
        "analysis": res,
        "best_cell": best,
        "best_cell_mean_f1": float(y[best_i].mean()),
        "significant_at_5pct": [k for k, v in res["anova"].items() if v.get("p", 1) < 0.05],
    }
    paths.write_json("doe.json", out)

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6))
    gm = y.mean()
    for ax, n, col in zip(axes[:3], names, range(3)):
        lo = y[design[:, col] < 0].mean()
        hi = y[design[:, col] > 0].mean()
        ax.plot([0, 1], [lo, hi], marker="o")
        ax.axhline(gm, color="grey", lw=0.6)
        ax.set_xticks([0, 1], [str(v) for v in LEVELS[n]])
        ax.set_title(f"main effect {n}", fontsize=9)
        ax.set_ylabel("val macro-F1")
    ax = axes[3]
    for lv, ls in ((-1, "--"), (1, "-")):
        sel = design[:, 2] == lv
        m = [y[sel & (design[:, 0] == a)].mean() for a in (-1, 1)]
        ax.plot([0, 1], m, ls, marker="o", label=f"C={LEVELS['C_augmentation'][(lv + 1) // 2]}")
    ax.set_xticks([0, 1], [str(v) for v in LEVELS["A_threshold"]])
    ax.set_title("interaction A x C", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(paths.figure("doe_effects.png"), dpi=120)
    plt.close(fig)
    print("effects", {k: round(v, 4) for k, v in res["effects"].items()})
    print("best", best, out["best_cell_mean_f1"], "significant", out["significant_at_5pct"])


if __name__ == "__main__":
    main()
