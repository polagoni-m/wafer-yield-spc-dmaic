"""Final step of the classifier work: the ONLY script that reads the test split.

Everything it uses is frozen beforehand: rule thresholds (tuned on train), the CNN recipe (chosen by the
DOE on validation data), the final CNN (trained on train, epoch picked on validation) and the decision
threshold (DOE best cell). The frozen configuration is hashed into the output; if test_metrics.json
already exists with a different hash, the script refuses to overwrite it unless --allow-config-change
is given, so the test set cannot silently become a tuning set.
"""
from __future__ import annotations

import argparse
import hashlib
import json

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from waferdmaic import cnn, paths, rules  # noqa: E402
from waferdmaic.metrics import decide, report  # noqa: E402
from waferdmaic.wafermap import CLASS_TO_ID, CLASSES  # noqa: E402


def plot_cm(rep, title, path):
    cm = np.array(rep["confusion"], float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(CLASSES)):
        for j in range(len(CLASSES)):
            ax.text(j, i, f"{int(cm[i, j])}", ha="center", va="center", fontsize=7,
                    color="white" if norm[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=45, ha="right")
    ax.set_yticks(range(len(CLASSES)), CLASSES)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, label="row-normalised (recall)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-config-change", action="store_true")
    a = ap.parse_args()
    work = paths.work_dir()
    rv = paths.read_json("rules_val.json")
    doe = paths.read_json("doe.json")
    final_summary = json.loads((work / "models" / "final" / "summary.json").read_text())
    threshold = float(doe["best_cell"]["A_threshold"])
    frozen = {"rule_thresholds": rv["thresholds"], "cnn_config": final_summary["config"],
              "cnn_best_epoch": final_summary["best_epoch"], "decision_threshold": threshold}
    h = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()[:16]
    prev = paths.RESULTS / "test_metrics.json"
    if prev.exists() and json.loads(prev.read_text())["frozen_config_hash"] != h and not a.allow_config_change:
        raise SystemExit("test_metrics.json was produced with a different frozen configuration; refusing to re-tune on test")

    lab = pd.read_parquet(work / "labelled.parquet")
    te = (lab["split"] == "test").to_numpy()
    y = lab.loc[te, "label"].map(CLASS_TO_ID).to_numpy()
    rule_rep = report(y, rules.predict(lab[te], rv["thresholds"]))
    res = final_summary["config"]["res"]
    maps = np.load(work / f"maps{res}.npy")[te]
    model = cnn.load(work / "models" / "final" / "best.pt")
    proba = cnn.predict_proba(model, maps)
    cnn_pred = decide(proba, threshold)
    rule_pred = rules.predict(lab[te], rv["thresholds"])
    cnn_rep = report(y, cnn_pred)
    pd.DataFrame({"wafer_id": lab.loc[te, "wafer_id"].to_numpy(), "rules_pred": [CLASSES[i] for i in rule_pred],
                  "cnn_pred": [CLASSES[i] for i in cnn_pred], "cnn_pattern_score": 1.0 - proba[:, -1]}
                 ).to_parquet(work / "test_predictions.parquet", index=False)
    cnn_argmax = report(y, proba.argmax(1))
    out = {
        "frozen_config": frozen,
        "frozen_config_hash": h,
        "n_test": int(te.sum()),
        "rules": rule_rep,
        "cnn": cnn_rep,
        "cnn_argmax_macro_f1": cnn_argmax["macro_f1"],
        "imbalance_handling": {
            "cnn_loss": "class-weighted cross-entropy, w_c ~ (n_max/n_c)^0.5",
            "cnn_augmentation": bool(final_summary["config"]["aug"]),
            "cnn_training_none_cap": final_summary["config"]["none_cap"],
            "metric": "macro-F1 and per-class recall (accuracy is dominated by the 'none' class)",
        },
    }
    paths.write_json("test_metrics.json", out)
    plot_cm(rule_rep, f"Rule-based baseline, test split (macro-F1 {rule_rep['macro_f1']:.3f})", paths.figure("cm_rules_test.png"))
    plot_cm(cnn_rep, f"CNN, test split (macro-F1 {cnn_rep['macro_f1']:.3f}, threshold {threshold})", paths.figure("cm_cnn_test.png"))
    print("rules macro-F1 %.4f  cnn macro-F1 %.4f (argmax %.4f)" % (rule_rep["macro_f1"], cnn_rep["macro_f1"], cnn_argmax["macro_f1"]))
    print({c: round(v["recall"], 3) for c, v in cnn_rep["per_class"].items()})


if __name__ == "__main__":
    main()
