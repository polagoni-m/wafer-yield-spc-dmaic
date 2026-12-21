"""Classical die-yield models as functions of lambda = A * D0 (die area x defect density).

* Poisson:            Y = exp(-AD)
* Murphy (triangular): Y = ((1 - exp(-AD)) / AD)^2
* Seeds (exponential): Y = 1 / (1 + AD)
* Negative binomial (Stapper): Y = (1 + AD/alpha)^-alpha   (alpha -> inf: Poisson, alpha = 1: Seeds)

Each can be scaled by a systematic (gross) yield limit Y0 in (0, 1].
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit


def poisson(ad):
    return np.exp(-np.asarray(ad, float))


def murphy(ad):
    ad = np.asarray(ad, float)
    safe = np.where(ad < 1e-9, 1e-9, ad)
    return np.where(ad < 1e-9, 1.0, ((1.0 - np.exp(-safe)) / safe) ** 2)


def seeds(ad):
    return 1.0 / (1.0 + np.asarray(ad, float))


def negbin(ad, alpha):
    return (1.0 + np.asarray(ad, float) / alpha) ** (-alpha)


MODELS = {
    "poisson": (lambda a, d0, y0: y0 * poisson(a * d0), ["D0", "Y0"]),
    "murphy": (lambda a, d0, y0: y0 * murphy(a * d0), ["D0", "Y0"]),
    "seeds": (lambda a, d0, y0: y0 * seeds(a * d0), ["D0", "Y0"]),
    "negbin": (lambda a, d0, y0, alpha: y0 * negbin(a * d0, alpha), ["D0", "Y0", "alpha"]),
}


def fit(model: str, area, y, weights=None, fix_y0: float | None = None) -> dict:
    """Weighted least-squares fit of Y(A) for one model. Returns parameters, residuals, SSE, AIC."""
    f, names = MODELS[model]
    area = np.asarray(area, float)
    y = np.asarray(y, float)
    sigma = None if weights is None else 1.0 / np.sqrt(np.asarray(weights, float))
    if fix_y0 is not None:
        g = (lambda a, d0: f(a, d0, fix_y0)) if model != "negbin" else (lambda a, d0, al: f(a, d0, fix_y0, al))
        p0 = [0.5] + ([2.0] if model == "negbin" else [])
        lb = [0.0] + ([0.05] if model == "negbin" else [])
        ub = [np.inf] + ([1e4] if model == "negbin" else [])
        fnames = ["D0"] + (["alpha"] if model == "negbin" else [])
    else:
        g = f
        p0 = [0.5, 0.95] + ([2.0] if model == "negbin" else [])
        lb = [0.0, 0.0] + ([0.05] if model == "negbin" else [])
        ub = [np.inf, 1.0] + ([1e4] if model == "negbin" else [])
        fnames = names
    popt, pcov = curve_fit(g, area, y, p0=p0, bounds=(lb, ub), sigma=sigma, maxfev=20000)
    pred = g(area, *popt)
    resid = y - pred
    w = np.ones_like(y) if weights is None else np.asarray(weights, float) / np.mean(weights)
    sse = float(np.sum(w * resid**2))
    n, k = len(y), len(popt)
    aic = float(n * np.log(sse / n) + 2 * k)
    perr = np.sqrt(np.clip(np.diag(pcov), 0, None))
    out = {"model": model, "params": dict(zip(fnames, map(float, popt))), "stderr": dict(zip(fnames, map(float, perr)))}
    if fix_y0 is not None:
        out["params"]["Y0"] = float(fix_y0)
    out.update(
        {
            "n_points": n,
            "weighted_sse": sse,
            "rmse": float(np.sqrt(np.mean(resid**2))),
            "aic": aic,
            "residuals": resid.tolist(),
            "predicted": pred.tolist(),
        }
    )
    return out


def poisson_density(yield_frac, area_cm2):
    """Poisson-equivalent killer-defect density D = -ln(Y)/A (defects per cm^2); Y clipped away from 0."""
    y = np.clip(np.asarray(yield_frac, float), 1e-6, 1.0)
    return -np.log(y) / area_cm2


def fit_window_negbin(m, y_m) -> dict:
    """Windowing method: Y(m) = (1 + m*lambda1/alpha)^-alpha for blocks of m dies (Stapper/Seeds).

    ``m`` = dies per block, ``y_m`` = fraction of complete blocks with no failing die.
    Returns lambda1 (mean killer defects per die) and the clustering parameter alpha.
    """
    m = np.asarray(m, float)
    y = np.asarray(y_m, float)
    f = lambda mm, lam, al: (1.0 + mm * lam / al) ** (-al)  # noqa: E731
    lam0 = -np.log(max(y[0], 1e-6))
    popt, pcov = curve_fit(f, m, y, p0=[max(lam0, 1e-3), 1.0], bounds=([1e-9, 0.01], [50.0, 1e4]), maxfev=20000)
    pred = f(m, *popt)
    return {
        "lambda_per_die": float(popt[0]),
        "alpha": float(popt[1]),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "poisson_rmse": float(np.sqrt(np.mean((y - np.exp(-m * lam0)) ** 2))),
    }
