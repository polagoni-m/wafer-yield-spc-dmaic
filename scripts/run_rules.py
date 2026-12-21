"""Step 4: tune the rule-based baseline on the training split and report it on validation.
The test split is not read here (see evaluate_test.py)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from waferdmaic import paths, rules
from waferdmaic.metrics import report
from waferdmaic.wafermap import CLASS_TO_ID


def main():
    lab = pd.read_parquet(paths.work_dir() / "labelled.parquet")
    y = lab["label"].map(CLASS_TO_ID).to_numpy()
    tr = (lab["split"] == "train").to_numpy()
    va = (lab["split"] == "val").to_numpy()
    th, hist = rules.tune(lab[tr], y[tr])
    out = {
        "thresholds": th,
        "default_thresholds": rules.DEFAULT,
        "tuning_macro_f1_history": hist,
        "train": report(y[tr], rules.predict(lab[tr], th)),
        "val": report(y[va], rules.predict(lab[va], th)),
        "val_with_default_thresholds": report(y[va], rules.predict(lab[va], rules.DEFAULT))["macro_f1"],
    }
    paths.write_json("rules_val.json", out)
    print("train macro-F1 %.3f  val macro-F1 %.3f" % (out["train"]["macro_f1"], out["val"]["macro_f1"]))
    print({c: round(v["recall"], 3) for c, v in out["val"]["per_class"].items()})


if __name__ == "__main__":
    main()
