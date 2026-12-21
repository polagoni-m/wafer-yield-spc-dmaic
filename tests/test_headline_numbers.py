"""Headline claims are tied to the exact JSON field they report.

test_readme_numbers.py only checks that every number in the docs exists *somewhere* in results/*.json,
so a wrong number that happens to equal another value would pass. Here each headline sentence or table row
is rebuilt from its own field and must appear verbatim in the document.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
R = {p.stem: json.loads(p.read_text()) for p in (REPO / "results").glob("*.json")}
README = (REPO / "README.md").read_text()
MEASURE = (REPO / "docs" / "dmaic" / "2_measure.md").read_text()
IMPROVE = (REPO / "docs" / "dmaic" / "4_improve.md").read_text()
CONTROL = (REPO / "docs" / "dmaic" / "5_control.md").read_text()


def claims():
    t, g, d, y, s, sc, o, ls = (R[k] for k in ("test_metrics", "gage_rr", "doe", "yield_models", "spc", "secom",
                                                 "oee", "lot_split_check"))
    g10, g100 = g["gage_10_parts"], g["gage_100_parts"]
    cap = s["capability_die_yield"]
    kd = y["killer_defect_density"]
    imr = s["i_mr_lot_mean_density"]
    m = sc["models"]
    out = [
        (README, f"CNN macro-F1 **{t['cnn']['macro_f1']:.3f}** vs rule-based baseline {t['rules']['macro_f1']:.3f}"),
        (README, f"{ls['cnn_test']['macro_f1']:.3f} vs {ls['rules_test']['macro_f1']:.3f} with lots kept apart"),
        (README, f"CNN macro-F1 {ls['cnn_test']['macro_f1']:.3f} and rules {ls['rules_test']['macro_f1']:.3f}"),
        (README, f"total Gage R&R {g10['pct_study_var']['Total Gage R&R']:.1f} % of study variation, ndc {g10['ndc']}; "
                 f"on 100 random wafers (narrower part spread) {g100['pct_study_var']['Total Gage R&R']:.1f} %, ndc {g100['ndc']}"),
        (README, f"best cell {d['best_cell_mean_f1']:.3f}; only the decision threshold is significant "
                 f"(effect {d['analysis']['effects']['A']:.4f})"),
        (README, f"mean {y['wafer_yield']['mean']:.3f}, median {y['wafer_yield']['median']:.3f}"),
        (README, f"D0 = {kd['D0_per_cm2']:.3f} +/- {kd['D0_stderr']:.3f} defects/cm^2"),
        (README, f"negative-binomial alpha {y['windowing']['alpha_all_median']:.2f} (all wafers), "
                 f"{y['windowing']['alpha_none_median']:.2f} ('none' wafers)"),
        (README, f"{100 * imr['signals']['fraction_beyond_3sigma']:.1f} % of lots beyond 3 sigma; plain p-chart "
                 f"{100 * s['attribute_charts']['p']['fraction_beyond_3sigma']:.1f} % vs Laney p' "
                 f"{100 * s['attribute_charts']['p_laney']['fraction_beyond_3sigma']:.1f} %"),
        (README, f"Cpk {cap['Cpk']:.2f}, Ppk {cap['Ppk']:.2f}, percentile Ppk {cap['Ppk_percentile']:.2f}"),
        (README, f"centre {imr['center']:.3f}, UCL {imr['ucl']:.3f}"),
        (README, f"ROC-AUC {m['random_forest']['roc_auc']['mean']:.3f} (random forest), "
                 f"{m['logistic_regression']['roc_auc']['mean']:.3f} (logistic regression); PR-AUC "
                 f"{m['random_forest']['pr_auc']['mean']:.3f} vs prevalence {sc['cv']['pr_auc_baseline_prevalence']:.3f}"),
        (README, f"fleet mean {o['fleet']['oee_mean']:.3f}; worst tool {o['fleet']['worst_oee']:.3f}"),
        (CONTROL, f"I-MR: centre {imr['center']:.3f}, UCL {imr['ucl']:.3f}, LCL {imr['lcl']:.3f}"),
        (MEASURE, f"Number of distinct categories (ndc): **{g10['ndc']}**"),
    ]
    for c, v in t["cnn"]["per_class"].items():
        rr = t["rules"]["per_class"][c]["recall"]
        out.append((README, f"| {c} | {v['support']:,} | {rr:.3f} | {v['recall']:.3f} | {v['precision']:.3f} | {v['f1']:.3f} |"))
    names = {"A": "A threshold", "B": "B resolution", "C": "C augmentation"}
    for term, row in d["analysis"]["anova"].items():
        if term in ("Error", "Total"):
            continue
        label = names.get(term, term)
        p = f"{row['p']:.1e}" if row["p"] < 1e-3 else f"{row['p']:.3f}"
        line = f"| {label} | {d['analysis']['effects'][term]:+.4f} | {row['SS']:.6f} | {row['F']:.2f} | {p} |"
        out += [(README, line), (IMPROVE, line)]
    for src in ("Total Gage R&R", "Repeatability", "Reproducibility", "Part-to-Part"):
        lab = {"Repeatability": "Repeatability (views)", "Reproducibility": "Reproducibility (seeds)",
               "Part-to-Part": "Part-to-part"}.get(src, src)
        out.append((MEASURE, f"| {lab} | {g10['variance'][src]:.6f} | {g10['pct_contribution'][src]:.2f} | "
                             f"{g10['pct_study_var'][src]:.2f} |"))
    return out


CLAIMS = claims()


@pytest.mark.parametrize("doc,text", CLAIMS, ids=[c[1][:50] for c in CLAIMS])
def test_headline_claim_matches_its_field(doc, text):
    assert text in doc, f"not found verbatim: {text!r}"
