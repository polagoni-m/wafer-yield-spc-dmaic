"""Two-level full-factorial designs: design matrix, effect estimates and ANOVA with replicates."""
from __future__ import annotations

import itertools

import numpy as np
from scipy import stats


def full_factorial(k: int) -> np.ndarray:
    """Coded (-1/+1) design in Yates standard order: first factor alternates fastest."""
    return np.array([[1 if (i >> j) & 1 else -1 for j in range(k)] for i in range(2**k)])


def effect_terms(k: int, names=None) -> list[tuple[str, tuple[int, ...]]]:
    names = names or [chr(ord("A") + i) for i in range(k)]
    terms = []
    for order in range(1, k + 1):
        for combo in itertools.combinations(range(k), order):
            terms.append(("*".join(names[i] for i in combo), combo))
    return terms


def analyze(design: np.ndarray, y: np.ndarray, names=None) -> dict:
    """``design`` (runs x k) coded +/-1, ``y`` (runs x replicates). Returns effects and an ANOVA table.

    Effect = mean(y | +) - mean(y | -) of the term's contrast column.
    SS = N * effect^2 / 4 with N = total observations; error from replicate scatter.
    """
    design = np.asarray(design)
    y = np.asarray(y, float)
    if y.ndim == 1:
        y = y[:, None]
    runs, n = y.shape
    k = design.shape[1]
    N = runs * n
    ybar = y.mean(axis=1)
    effects = {}
    rows = {}
    for name, combo in effect_terms(k, names):
        col = np.prod(design[:, combo], axis=1)
        eff = (ybar[col > 0].mean() - ybar[col < 0].mean())
        ss = N * eff**2 / 4.0
        effects[name] = float(eff)
        rows[name] = {"df": 1, "SS": float(ss)}
    ss_t = float(np.sum((y - y.mean()) ** 2))
    ss_e = float(np.sum((y - ybar[:, None]) ** 2))
    df_e = runs * (n - 1)
    out = {"effects": effects, "grand_mean": float(y.mean()), "anova": rows}
    if df_e > 0:
        ms_e = ss_e / df_e
        for r in rows.values():
            r["MS"] = r["SS"]
            r["F"] = r["SS"] / ms_e if ms_e > 0 else float("inf")
            r["p"] = float(stats.f.sf(r["F"], 1, df_e))
        rows["Error"] = {"df": df_e, "SS": ss_e, "MS": ms_e}
    rows["Total"] = {"df": N - 1, "SS": ss_t}
    return out
