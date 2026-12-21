"""Analyze phase: Pareto of defect classes, fishbone diagram, hypothesis tests with p-values.

With very large n almost any difference is "significant", so every test also reports an effect size
(Cramer's V, epsilon-squared or rank-biserial correlation) and the decision is read from both.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from waferdmaic import fishbone, paths  # noqa: E402
from waferdmaic.wafermap import PATTERNS  # noqa: E402

CAUSES = {
    "Machine": ["etch / deposition chamber non-uniformity", "RTP temperature control", "CMP pad / head wear",
                "slit-valve leak, pump vibration"],
    "Method": ["photoresist strip / clean recipe", "spin-coat dispense profile", "edge-bead removal setting",
               "implant charge control"],
    "Material": ["incoming wafer flatness", "slurry particle agglomerates", "resist lot variation",
                 "chemical purity"],
    "Measurement": ["classifier repeatability (Gage R&R)", "bin-map threshold / recipe", "map resolution",
                    "label noise in training maps"],
    "Man / handling": ["transfer-robot contact", "FOUP loading", "manual wafer handling", "PM execution"],
    "Environment": ["airborne particles", "humidity / temperature drift", "vacuum / gas bursts",
                    "vibration"],
}


def cramers_v(table):
    chi2 = stats.chi2_contingency(table)[0]
    n = table.to_numpy().sum()
    r, k = table.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


def main():
    work = paths.work_dir()
    w = pd.read_parquet(work / "wafers.parquet").merge(pd.read_parquet(work / "wafer_yield.parquet"), on="wafer_id")
    lab = w[w["label"].notna()].copy()
    pat = lab[lab["label"] != "none"]

    # Pareto by wafer count and by failing dies above the 'none' baseline fail rate
    base_rate = lab.loc[lab["label"] == "none", "n_fail"].sum() / lab.loc[lab["label"] == "none", "n_dies"].sum()
    g = pat.groupby("label").agg(wafers=("wafer_id", "size"), fails=("n_fail", "sum"), dies=("n_dies", "sum"))
    g["excess_fail_dies"] = g["fails"] - base_rate * g["dies"]
    par_w = g["wafers"].sort_values(ascending=False)
    # a class whose fail rate is below the 'none' baseline contributes no excess loss (clipped at 0)
    par_f = g["excess_fail_dies"].clip(lower=0).sort_values(ascending=False)

    tests = {}
    # H1: die yield differs across the 8 pattern classes (Kruskal-Wallis)
    groups = [pat.loc[pat["label"] == c, "die_yield"].to_numpy() for c in PATTERNS]
    h, p = stats.kruskal(*groups)
    n = sum(len(x) for x in groups)
    tests["H1_yield_differs_by_pattern"] = {
        "test": "Kruskal-Wallis", "H": float(h), "p": float(p), "n": int(n),
        "epsilon_squared": float((h - len(groups) + 1) / (n - len(groups))),
        "median_yield_by_class": {c: float(np.median(x)) for c, x in zip(PATTERNS, groups)},
    }
    # H2: Edge-Ring vs none die yield (Mann-Whitney, one-sided: Edge-Ring lower)
    er = lab.loc[lab["label"] == "Edge-Ring", "die_yield"]
    no = lab.loc[lab["label"] == "none", "die_yield"]
    u, p = stats.mannwhitneyu(er, no, alternative="less")
    tests["H2_edge_ring_lower_yield_than_none"] = {
        "test": "Mann-Whitney U (one-sided)", "U": float(u), "p": float(p),
        "rank_biserial": float(1 - 2 * u / (len(er) * len(no))),
        "median_edge_ring": float(er.median()), "median_none": float(no.median()),
    }
    # H3: pattern occurrence vs wafer slot position in the lot (1-12 vs 13-25), chi-square
    lab["slot_half"] = np.where(lab["wafer_index"] <= 12, "slots 1-12", "slots 13-25")
    lab["has_pattern"] = lab["label"] != "none"
    t3 = pd.crosstab(lab["slot_half"], lab["has_pattern"])
    chi2, p, dof, _ = stats.chi2_contingency(t3)
    tests["H3_pattern_rate_vs_slot_half"] = {
        "test": "chi-square 2x2", "chi2": float(chi2), "p": float(p), "dof": int(dof), "cramers_v": cramers_v(t3),
        "pattern_rate": {k: float(v) for k, v in lab.groupby("slot_half")["has_pattern"].mean().items()},
    }
    # H4: pattern-class mix differs between the 5 largest products among patterned wafers
    top5 = pat["die_size"].value_counts().head(5).index
    t4 = pd.crosstab(pat.loc[pat["die_size"].isin(top5), "die_size"], pat.loc[pat["die_size"].isin(top5), "label"])
    chi2, p, dof, _ = stats.chi2_contingency(t4)
    tests["H4_pattern_mix_vs_product"] = {
        "test": "chi-square", "chi2": float(chi2), "p": float(p), "dof": int(dof), "cramers_v": cramers_v(t4),
        "products": [int(x) for x in top5],
    }
    # H5: Edge-Ring share among patterned wafers, first vs second half of lot-number order
    med_lot = pat["lot_id"].median()
    pat2 = pat.assign(period=np.where(pat["lot_id"] <= med_lot, "early lots", "late lots"),
                      edge_ring=pat["label"] == "Edge-Ring")
    t5 = pd.crosstab(pat2["period"], pat2["edge_ring"])
    chi2, p, dof, _ = stats.chi2_contingency(t5)
    tests["H5_edge_ring_share_early_vs_late_lots"] = {
        "test": "chi-square 2x2", "chi2": float(chi2), "p": float(p), "dof": int(dof), "cramers_v": cramers_v(t5),
        "edge_ring_share": {k: float(v) for k, v in pat2.groupby("period")["edge_ring"].mean().items()},
    }

    out = {
        "pareto_by_wafers": {k: int(v) for k, v in par_w.items()},
        "pareto_by_wafers_cum_pct": {k: float(v) for k, v in (100 * par_w.cumsum() / par_w.sum()).items()},
        "pareto_by_excess_fail_dies": {k: float(v) for k, v in par_f.items()},
        "pareto_by_excess_fail_dies_cum_pct": {k: float(v) for k, v in (100 * par_f.cumsum() / par_f.sum()).items()},
        "excess_fail_dies_unclipped": {k: float(v) for k, v in g["excess_fail_dies"].items()},
        "fail_rate_by_class": {k: float(v) for k, v in (g["fails"] / g["dies"]).items()},
        "none_baseline_fail_rate": float(base_rate),
        "n_patterned_wafers": int(len(pat)),
        "tests": tests,
    }
    paths.write_json("analyze.json", out)

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    for ax, s, ttl in ((axes[0], par_w, "patterned wafers (labelled set)"), (axes[1], par_f, "failing dies above 'none' baseline rate")):
        ax.bar(s.index, s.values, color="C0")
        ax2 = ax.twinx()
        ax2.plot(s.index, 100 * s.cumsum() / s.sum(), color="C3", marker="o")
        ax2.set_ylim(0, 105)
        ax2.set_ylabel("cumulative %")
        ax.set_title(f"Pareto: {ttl}", fontsize=9)
        ax.tick_params(axis="x", rotation=40)
    fig.tight_layout()
    fig.savefig(paths.figure("pareto_defect_classes.png"), dpi=120)
    plt.close(fig)

    fishbone.draw("Patterned yield loss\non WM-811K wafers", CAUSES, paths.figure("fishbone.png"),
                  title="Fishbone: candidate causes of patterned yield loss (hypotheses for investigation)")
    for k, v in tests.items():
        print(k, "p=%.3g" % v["p"], {kk: vv for kk, vv in v.items() if kk in ("cramers_v", "epsilon_squared", "rank_biserial")})
    print(par_w.to_dict())


if __name__ == "__main__":
    main()
