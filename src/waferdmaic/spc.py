"""Statistical process control: control-chart constants, X-bar/R, p, u, Laney p'/u', Western Electric rules,
and process capability (Cpk/Ppk, plus a percentile-based index for non-normal data).

Control-chart constants are computed from first principles (distribution of the range of n normal
observations), so the unit tests can compare them with the printed textbook table.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy import integrate, stats


# ---------------------------------------------------------------- constants
@lru_cache(maxsize=None)
def d2(n: int) -> float:
    """Mean of the relative range W = R/sigma for samples of size n."""
    f = lambda x: 1.0 - stats.norm.cdf(x) ** n - stats.norm.sf(x) ** n  # noqa: E731
    return integrate.quad(f, -np.inf, np.inf, epsabs=1e-12)[0]


@lru_cache(maxsize=None)
def d3(n: int) -> float:
    """Standard deviation of the relative range W = R/sigma for samples of size n."""
    Phi = stats.norm.cdf

    def g(y, x):  # integrand over x < y of P(W > y - x)... via E[W^2] = 2∫∫_{x<y} [1 - F(y)^n - (1-F(x))^n + (F(y)-F(x))^n]
        return 1.0 - Phi(y) ** n - (1.0 - Phi(x)) ** n + (Phi(y) - Phi(x)) ** n

    ew2 = 2.0 * integrate.dblquad(g, -8, 8, lambda x: x, lambda x: 8, epsabs=1e-10)[0]
    return float(np.sqrt(ew2 - d2(n) ** 2))


def xbar_r_constants(n: int) -> dict:
    a, b = d2(n), d3(n)
    return {
        "n": n,
        "d2": a,
        "d3": b,
        "A2": 3.0 / (a * np.sqrt(n)),
        "D3": max(0.0, 1.0 - 3.0 * b / a),
        "D4": 1.0 + 3.0 * b / a,
    }


# ---------------------------------------------------------------- charts
@dataclass
class Chart:
    name: str
    values: np.ndarray
    center: float
    lcl: np.ndarray
    ucl: np.ndarray
    sigma: np.ndarray  # one-sigma width of the plotted statistic at each point

    def as_dict(self, labels=None) -> dict:
        d = {
            "name": self.name,
            "center": float(self.center),
            "values": np.asarray(self.values, float).tolist(),
            "lcl": np.asarray(self.lcl, float).tolist(),
            "ucl": np.asarray(self.ucl, float).tolist(),
        }
        if labels is not None:
            d["labels"] = list(labels)
        return d


def xbar_r(subgroups: np.ndarray, phase1: int | None = None) -> tuple[Chart, Chart, dict]:
    """X-bar and R charts for a (k, n) array of subgroups; limits from the first ``phase1`` subgroups."""
    x = np.asarray(subgroups, float)
    k, n = x.shape
    c = xbar_r_constants(n)
    p1 = x[: phase1 or k]
    xbar = x.mean(axis=1)
    r = x.max(axis=1) - x.min(axis=1)
    xbb = p1.mean()
    rbar = (p1.max(axis=1) - p1.min(axis=1)).mean()
    ones = np.ones(k)
    sx = c["A2"] * rbar / 3.0
    xc = Chart("xbar", xbar, xbb, ones * (xbb - c["A2"] * rbar), ones * (xbb + c["A2"] * rbar), ones * sx)
    rc = Chart("R", r, rbar, ones * c["D3"] * rbar, ones * c["D4"] * rbar, ones * c["d3"] * rbar / c["d2"])
    info = dict(c, xbarbar=xbb, rbar=rbar, sigma_within=rbar / c["d2"], phase1_subgroups=len(p1))
    return xc, rc, info


def i_mr(x: np.ndarray, phase1: int | None = None) -> tuple[Chart, Chart, dict]:
    """Individuals and moving-range charts (sigma = MR-bar / d2(2)); limits from the first ``phase1`` points."""
    x = np.asarray(x, float)
    k = len(x)
    p1 = x[: phase1 or k]
    mr = np.abs(np.diff(x))
    mrbar = np.mean(np.abs(np.diff(p1)))
    c = xbar_r_constants(2)
    sig = mrbar / c["d2"]
    center = p1.mean()
    ones = np.ones(k)
    ic = Chart("I", x, center, ones * (center - 3 * sig), ones * (center + 3 * sig), ones * sig)
    mrv = np.concatenate([[np.nan], mr])
    mc = Chart("MR", mrv, mrbar, ones * 0.0, ones * c["D4"] * mrbar, ones * c["d3"] * sig)
    return ic, mc, {"center": center, "mrbar": mrbar, "sigma": sig, "phase1_points": len(p1)}


def p_chart(defective: np.ndarray, n: np.ndarray, laney: bool = False) -> Chart:
    """p-chart (fraction defective) with variable sample sizes; optional Laney p' over-dispersion correction."""
    d = np.asarray(defective, float)
    n = np.asarray(n, float)
    p = d / n
    pbar = d.sum() / n.sum()
    s = np.sqrt(pbar * (1 - pbar) / n)
    name = "p"
    if laney:
        z = (p - pbar) / s
        sigma_z = np.mean(np.abs(np.diff(z))) / 1.128
        s = s * sigma_z
        name = "p_laney"
    return Chart(name, p, pbar, np.clip(pbar - 3 * s, 0, None), pbar + 3 * s, s)


def u_chart(defects: np.ndarray, units: np.ndarray, laney: bool = False) -> Chart:
    """u-chart (defects per unit) with variable number of inspection units; optional Laney u'."""
    c = np.asarray(defects, float)
    n = np.asarray(units, float)
    u = c / n
    ubar = c.sum() / n.sum()
    s = np.sqrt(ubar / n)
    name = "u"
    if laney:
        z = (u - ubar) / s
        sigma_z = np.mean(np.abs(np.diff(z))) / 1.128
        s = s * sigma_z
        name = "u_laney"
    return Chart(name, u, ubar, np.clip(ubar - 3 * s, 0, None), ubar + 3 * s, s)


# ---------------------------------------------------------------- Western Electric rules
def western_electric(values, center, sigma) -> dict[int, list[int]]:
    """Western Electric rules 1-4. Returns {rule: [indices of the point that completes a violation]}.

    1: one point beyond 3 sigma.
    2: two of three consecutive points beyond 2 sigma on the same side.
    3: four of five consecutive points beyond 1 sigma on the same side.
    4: eight consecutive points on the same side of the center line.
    ``sigma`` may be a scalar or a per-point array (variable-limit charts).
    """
    x = np.asarray(values, float)
    s = np.broadcast_to(np.asarray(sigma, float), x.shape)
    z = (x - center) / s
    z = np.where(np.isnan(z), 0.0, z)
    out = {1: [], 2: [], 3: [], 4: []}
    for i in range(len(z)):
        if abs(z[i]) > 3:
            out[1].append(i)
        for rule, win, need, lim in ((2, 3, 2, 2.0), (3, 5, 4, 1.0)):
            if i >= win - 1:
                w = z[i - win + 1 : i + 1]
                for sign in (1, -1):
                    # the point that completes the pattern must itself be beyond the limit
                    if sign * z[i] > lim and np.sum(sign * w > lim) >= need:
                        out[rule].append(i)
                        break
        if i >= 7:
            w = z[i - 7 : i + 1]
            if np.all(w > 0) or np.all(w < 0):
                out[4].append(i)
    return out


# ---------------------------------------------------------------- capability
def capability(x: np.ndarray, lsl: float | None = None, usl: float | None = None, sigma_within: float | None = None) -> dict:
    """Cpk (within-subgroup sigma) and Ppk (overall sigma), plus normality checks and a percentile index.

    The percentile (ISO 22514-2 style) index replaces mu +/- 3 sigma with the 0.135 % / 50 % / 99.865 %
    empirical quantiles, so it does not rely on normality.
    """
    x = np.asarray(x, float)
    mu = x.mean()
    s_overall = x.std(ddof=1)
    sw = sigma_within if sigma_within is not None else s_overall

    def idx(sig):
        vals = []
        if usl is not None:
            vals.append((usl - mu) / (3 * sig))
        if lsl is not None:
            vals.append((mu - lsl) / (3 * sig))
        return min(vals)

    q_lo, q_med, q_hi = np.quantile(x, [0.00135, 0.5, 0.99865])
    perc = []
    if usl is not None:
        perc.append((usl - q_med) / (q_hi - q_med))
    if lsl is not None:
        perc.append((q_med - lsl) / (q_med - q_lo))
    sub = x if len(x) <= 5000 else np.random.default_rng(0).choice(x, 5000, replace=False)
    ad = stats.anderson(x, dist="norm")
    sw_stat, sw_p = stats.shapiro(sub)
    frac_out = 0.0
    if lsl is not None:
        frac_out += float(np.mean(x < lsl))
    if usl is not None:
        frac_out += float(np.mean(x > usl))
    return {
        "n": int(len(x)),
        "mean": float(mu),
        "sigma_within": float(sw),
        "sigma_overall": float(s_overall),
        "lsl": lsl,
        "usl": usl,
        "Cpk": float(idx(sw)),
        "Ppk": float(idx(s_overall)),
        "Ppk_percentile": float(min(perc)),
        "observed_fraction_out_of_spec": frac_out,
        "skewness": float(stats.skew(x)),
        "anderson_darling_stat": float(ad.statistic),
        "anderson_darling_crit_5pct": float(ad.critical_values[2]),
        "shapiro_wilk_p": float(sw_p),
        "shapiro_wilk_n": int(len(sub)),
        "normal_at_5pct": bool(ad.statistic < ad.critical_values[2]),
    }
