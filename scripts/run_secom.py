"""Step: defect-to-process correlation on UCI SECOM (1567 runs x 590 sensors, 104 fails).

Models: L2 logistic regression and random forest, both class-balanced, in a leak-free pipeline,
5-fold stratified CV repeated 3 times. Candidate sensors are ranked by three views:
(a) Mann-Whitney U test per sensor with Benjamini-Hochberg FDR, (b) random-forest permutation importance
on held-out folds, (c) how often logistic regression selects the sensor in the top-k across folds.
These are statistical associations with the pass/fail label, NOT causal findings.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from waferdmaic import paths  # noqa: E402
from waferdmaic.secom import ColumnScreen, load  # noqa: E402

K = 40
SEED = 0


def make(model):
    return Pipeline([
        ("screen", ColumnScreen(0.5)),
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
        ("select", SelectKBest(f_classif, k=K)),
        ("model", model),
    ])


def models():
    return {
        "logistic_regression": LogisticRegression(C=0.1, class_weight="balanced", max_iter=5000),
        "random_forest": RandomForestClassifier(n_estimators=400, min_samples_leaf=3, class_weight="balanced_subsample",
                                                n_jobs=-1, random_state=SEED),
    }


def main():
    X, y, ts = load(paths.secom_dir())
    screen = ColumnScreen(0.5).fit(X)
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    scores = {m: {"roc_auc": [], "pr_auc": [], "balanced_accuracy": []} for m in models()}
    perm_imp = pd.Series(0.0, index=X.columns)
    lr_selected = pd.Series(0, index=X.columns)
    n_folds = 0
    for tr, te in cv.split(X, y):
        n_folds += 1
        for name, mdl in models().items():
            pipe = make(mdl).fit(X.iloc[tr], y[tr])
            p = pipe.predict_proba(X.iloc[te])[:, 1]
            scores[name]["roc_auc"].append(roc_auc_score(y[te], p))
            scores[name]["pr_auc"].append(average_precision_score(y[te], p))
            scores[name]["balanced_accuracy"].append(balanced_accuracy_score(y[te], (p >= 0.5).astype(int)))
            kept = pipe.named_steps["screen"].columns_
            sel = np.asarray(kept)[pipe.named_steps["select"].get_support()]
            if name == "logistic_regression":
                coef = np.abs(pipe.named_steps["model"].coef_[0])
                top = sel[np.argsort(coef)[::-1][:10]]
                lr_selected[top] += 1
            else:
                # held-out permutation importance of the sensors the fold selected (others are unused: 0)
                base = roc_auc_score(y[te], p)
                rng = np.random.default_rng(SEED + n_folds)
                for c in sel:
                    drops = []
                    for _ in range(3):
                        Xp = X.iloc[te].copy()
                        Xp[c] = rng.permutation(Xp[c].to_numpy())
                        drops.append(base - roc_auc_score(y[te], pipe.predict_proba(Xp)[:, 1]))
                    perm_imp[c] += float(np.mean(drops))
    perm_imp /= n_folds

    # univariate association on screened sensors (whole data set, descriptive)
    cols = screen.columns_
    pvals, effect = [], []
    for c in cols:
        a = X.loc[y == 1, c].dropna()
        b = X.loc[y == 0, c].dropna()
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        pvals.append(p)
        effect.append(2 * u / (len(a) * len(b)) - 1)  # rank-biserial correlation
    q = multipletests(pvals, method="fdr_bh")[1]
    uni = pd.DataFrame({"sensor": cols, "mw_p": pvals, "bh_q": q, "rank_biserial": effect}).set_index("sensor")
    uni["perm_importance_auc"] = perm_imp.reindex(cols).to_numpy()
    uni["lr_top10_freq"] = (lr_selected.reindex(cols) / n_folds).to_numpy()
    uni["rank_mw"] = uni["mw_p"].rank()
    uni["rank_perm"] = (-uni["perm_importance_auc"]).rank()
    uni["rank_lr"] = (-uni["lr_top10_freq"]).rank()
    uni["mean_rank"] = uni[["rank_mw", "rank_perm", "rank_lr"]].mean(axis=1)
    uni = uni.sort_values("mean_rank")
    uni.head(30).reset_index().to_csv(paths.RESULTS / "secom_sensor_ranking.csv", index=False, float_format="%.6g")

    summ = {m: {k: {"mean": float(np.mean(v)), "std": float(np.std(v, ddof=1))} for k, v in s.items()} for m, s in scores.items()}
    out = {
        "data": {
            "n_runs": int(len(y)),
            "n_sensors": int(X.shape[1]),
            "n_fail": int(y.sum()),
            "fail_rate": float(y.mean()),
            "date_range": [str(ts.min()), str(ts.max())],
            "missing_cell_frac": float(X.isna().mean().mean()),
        },
        "preprocessing": {
            "max_missing_frac": 0.5,
            "dropped_missing": screen.n_dropped_missing_,
            "dropped_constant": screen.n_dropped_constant_,
            "kept_after_screen": len(cols),
            "imputation": "median (fit per training fold)",
            "selection": f"SelectKBest(f_classif, k={K}) inside each fold",
        },
        "cv": {"scheme": "RepeatedStratifiedKFold 5 x 3", "folds": n_folds, "pr_auc_baseline_prevalence": float(y.mean())},
        "models": summ,
        "n_sensors_bh_q_below_0.05": int((uni["bh_q"] < 0.05).sum()),
        "top_candidates": uni.head(10).reset_index().to_dict(orient="records"),
        "interpretation": "statistical association with the pass/fail label only; not evidence of causation",
    }
    paths.write_json("secom.json", out)

    top = uni.head(15)
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top.index[::-1], top["perm_importance_auc"][::-1])
    ax.set_xlabel("held-out permutation importance (drop in ROC-AUC), random forest")
    ax.set_title("SECOM: top-15 candidate sensors by mean rank\n(statistical association, not causation)", fontsize=9)
    fig.tight_layout()
    fig.savefig(paths.figure("secom_top_sensors.png"), dpi=120)
    plt.close(fig)
    print(summ)
    print(uni.head(10)[["mw_p", "bh_q", "rank_biserial", "perm_importance_auc", "lr_top10_freq"]])


if __name__ == "__main__":
    main()
