"""Crossed Gage R&R by the ANOVA method (two-way random effects, parts x operators, r replicates).

Follows the AIAG MSA / Montgomery formulation:
  sigma2_repeat   = MS_E
  sigma2_PxO      = (MS_PO - MS_E) / r
  sigma2_operator = (MS_O - MS_PO) / (p r)
  sigma2_part     = (MS_P - MS_PO) / (o r)
Negative estimates are set to zero. If the part x operator interaction is not significant
(p > alpha_interaction, 0.25 by convention) it is pooled into the error term.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def anova_gage_rr(y: np.ndarray, alpha_interaction: float = 0.25, k_sigma: float = 6.0, tolerance: float | None = None) -> dict:
    """``y`` has shape (parts, operators, replicates)."""
    y = np.asarray(y, float)
    p, o, r = y.shape
    gm = y.mean()
    mp = y.mean(axis=(1, 2))
    mo = y.mean(axis=(0, 2))
    mpo = y.mean(axis=2)
    ss_p = o * r * np.sum((mp - gm) ** 2)
    ss_o = p * r * np.sum((mo - gm) ** 2)
    ss_po = r * np.sum((mpo - mp[:, None] - mo[None, :] + gm) ** 2)
    ss_e = np.sum((y - mpo[:, :, None]) ** 2)
    ss_t = np.sum((y - gm) ** 2)
    df_p, df_o, df_po, df_e = p - 1, o - 1, (p - 1) * (o - 1), p * o * (r - 1)
    ms_p, ms_o, ms_po = ss_p / df_p, ss_o / df_o, ss_po / df_po
    ms_e = ss_e / df_e if df_e > 0 else np.nan
    f_po = ms_po / ms_e
    p_po = float(stats.f.sf(f_po, df_po, df_e))
    table = {
        "Part": {"df": df_p, "SS": ss_p, "MS": ms_p},
        "Operator": {"df": df_o, "SS": ss_o, "MS": ms_o},
        "Part*Operator": {"df": df_po, "SS": ss_po, "MS": ms_po, "F": f_po, "p": p_po},
        "Repeatability": {"df": df_e, "SS": ss_e, "MS": ms_e},
        "Total": {"df": p * o * r - 1, "SS": ss_t},
    }
    pooled = p_po > alpha_interaction
    if pooled:
        ms_err = (ss_po + ss_e) / (df_po + df_e)
        denom, df_den = ms_err, df_po + df_e
        var_rep, var_po = ms_err, 0.0
    else:
        denom, df_den = ms_po, df_po
        var_rep, var_po = ms_e, max(0.0, (ms_po - ms_e) / r)
    f_p, f_o = ms_p / denom, ms_o / denom
    table["Part"].update({"F": f_p, "p": float(stats.f.sf(f_p, df_p, df_den))})
    table["Operator"].update({"F": f_o, "p": float(stats.f.sf(f_o, df_o, df_den))})
    var_op = max(0.0, (ms_o - denom) / (p * r))
    var_part = max(0.0, (ms_p - denom) / (o * r))
    var_repro = var_op + var_po
    var_grr = var_rep + var_repro
    var_tot = var_grr + var_part
    comps = {
        "Total Gage R&R": var_grr,
        "Repeatability": var_rep,
        "Reproducibility": var_repro,
        "Operator": var_op,
        "Part*Operator": var_po,
        "Part-to-Part": var_part,
        "Total Variation": var_tot,
    }
    out = {
        "parts": p,
        "operators": o,
        "replicates": r,
        "interaction_pooled": bool(pooled),
        "anova": {k: {kk: float(vv) for kk, vv in v.items()} for k, v in table.items()},
        "variance": {k: float(v) for k, v in comps.items()},
        "pct_contribution": {k: float(100 * v / var_tot) if var_tot > 0 else np.nan for k, v in comps.items()},
        "study_var": {k: float(k_sigma * np.sqrt(v)) for k, v in comps.items()},
        "pct_study_var": {k: float(100 * np.sqrt(v / var_tot)) if var_tot > 0 else np.nan for k, v in comps.items()},
        "ndc": int(np.floor(1.41 * np.sqrt(var_part / var_grr))) if var_grr > 0 else None,
        "k_sigma": k_sigma,
    }
    if tolerance:
        out["pct_tolerance"] = {k: float(100 * k_sigma * np.sqrt(v) / tolerance) for k, v in comps.items()}
    return out
