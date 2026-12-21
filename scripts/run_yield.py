"""Step 2: die yield per wafer, yield-model fits (Poisson / Murphy / Seeds / negative binomial),
killer-defect density, and the windowing estimate of the clustering parameter alpha.

Stated assumptions (WM-811K has no physical dimensions):
* 300 mm wafers with 3 mm edge exclusion -> usable area pi * 14.7^2 = 678.9 cm^2.
* die area A = usable area / dies per wafer (dies tile the usable area, scribe lanes ignored).
* every failing die in the map is counted as one killer defect event (bin maps do not separate
  parametric from defect fails), so D0 is a "killer-defect-equivalent" density in defects/cm^2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from waferdmaic import paths, yieldmodels as ym  # noqa: E402
from waferdmaic.wafermap import WINDOWS  # noqa: E402

WAFER_DIAMETER_MM = 300.0
EDGE_EXCLUSION_MM = 3.0
USABLE_AREA_CM2 = float(np.pi * ((WAFER_DIAMETER_MM / 2 - EDGE_EXCLUSION_MM) / 10.0) ** 2)
MIN_WAFERS_PER_PRODUCT = 200
DIE_COUNT_RANGE = (100, 10000)


def product_table(w: pd.DataFrame) -> pd.DataFrame:
    g = w.groupby("die_size").agg(n_wafers=("wafer_id", "size"), dies=("n_dies", "sum"), fails=("n_fail", "sum"),
                                  median_wafer_yield=("die_yield", "median"))
    g["yield"] = 1 - g["fails"] / g["dies"]
    g["area_cm2"] = USABLE_AREA_CM2 / g.index.to_numpy()
    sel = (g["n_wafers"] >= MIN_WAFERS_PER_PRODUCT) & (g.index >= DIE_COUNT_RANGE[0]) & (g.index <= DIE_COUNT_RANGE[1])
    return g[sel].reset_index()


def fit_all(t: pd.DataFrame, label: str) -> dict:
    res = {}
    for m in ("poisson", "murphy", "seeds", "negbin"):
        r = ym.fit(m, t["area_cm2"], t["yield"], weights=t["n_wafers"])
        res[m] = r
    best = min(res, key=lambda k: res[k]["aic"])
    return {"subset": label, "n_products": int(len(t)), "n_wafers": int(t["n_wafers"].sum()), "fits": res, "best_by_aic": best,
            "products": {"die_count": t["die_size"].tolist(), "area_cm2": t["area_cm2"].tolist(), "yield": t["yield"].tolist(),
                         "n_wafers": t["n_wafers"].tolist()}}


def main():
    work = paths.work_dir()
    w = pd.read_parquet(work / "wafers.parquet")
    w["die_yield"] = 1 - w["n_fail"] / w["n_dies"]
    w["area_cm2"] = USABLE_AREA_CM2 / w["n_dies"]
    w["defect_density_cm2"] = ym.poisson_density(w["die_yield"], w["area_cm2"])
    w[["wafer_id", "die_yield", "area_cm2", "defect_density_cm2"]].to_parquet(work / "wafer_yield.parquet", index=False)

    all_t = product_table(w)
    none_t = product_table(w[w["label"] == "none"])
    fits_all = fit_all(all_t, "all wafers")
    fits_none = fit_all(none_t, "wafers labelled 'none' (no systematic pattern)")

    # windowing method on the 20 largest products (all wafers of each product pooled)
    win = np.load(work / "windows.npy")
    m_dies = np.array([a * b for a, b in WINDOWS], float)
    top = w["die_size"].value_counts()
    top = top[(top.index >= DIE_COUNT_RANGE[0]) & (top.index <= DIE_COUNT_RANGE[1])].head(20)
    wfit = []
    for ds, nw in top.items():
        for subset, mask in (("all", w["die_size"] == ds), ("none", (w["die_size"] == ds) & (w["label"] == "none"))):
            idx = np.flatnonzero(mask.to_numpy())
            if len(idx) < 30:
                continue
            c = win[idx].sum(axis=0)
            y_m = c[:, 1] / np.maximum(c[:, 0], 1)
            r = ym.fit_window_negbin(m_dies, y_m)
            r.update({"die_count": int(ds), "subset": subset, "n_wafers": int(len(idx)), "y_m": y_m.tolist()})
            wfit.append(r)
    alpha_all = np.array([r["alpha"] for r in wfit if r["subset"] == "all"])
    alpha_none = np.array([r["alpha"] for r in wfit if r["subset"] == "none"])

    best = fits_none["best_by_aic"]
    d0 = fits_none["fits"][best]["params"]["D0"]
    out = {
        "assumptions": {
            "wafer_diameter_mm": WAFER_DIAMETER_MM,
            "edge_exclusion_mm": EDGE_EXCLUSION_MM,
            "usable_area_cm2": USABLE_AREA_CM2,
            "die_area_rule": "usable_area / dies_per_wafer",
            "min_wafers_per_product": MIN_WAFERS_PER_PRODUCT,
            "die_count_range": list(DIE_COUNT_RANGE),
            "defect_definition": "each failing die counted as killer-defect-equivalent",
        },
        "wafer_yield": {
            "n_wafers": int(len(w)),
            "mean": float(w["die_yield"].mean()),
            "median": float(w["die_yield"].median()),
            "p05": float(w["die_yield"].quantile(0.05)),
            "p95": float(w["die_yield"].quantile(0.95)),
            "mean_by_label": {k: float(v) for k, v in w.groupby(w["label"].fillna("unlabelled"))["die_yield"].mean().items()},
        },
        "fit_all_wafers": fits_all,
        "fit_none_wafers": fits_none,
        "killer_defect_density": {
            "model": best,
            "D0_per_cm2": d0,
            "D0_stderr": fits_none["fits"][best]["stderr"]["D0"],
            "Y0": fits_none["fits"][best]["params"]["Y0"],
            "subset": fits_none["subset"],
            "median_wafer_poisson_D_per_cm2": float(w.loc[w["label"] == "none", "defect_density_cm2"].median()),
        },
        "windowing": {
            "block_dies": m_dies.tolist(),
            "alpha_all_median": float(np.median(alpha_all)),
            "alpha_all_iqr": [float(np.quantile(alpha_all, 0.25)), float(np.quantile(alpha_all, 0.75))],
            "alpha_none_median": float(np.median(alpha_none)),
            "alpha_none_iqr": [float(np.quantile(alpha_none, 0.25)), float(np.quantile(alpha_none, 0.75))],
            "n_products": int(len(alpha_all)),
            "per_product": wfit,
        },
    }
    paths.write_json("yield_models.json", out)

    # figures
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for ax, fr in zip(axes, (fits_all, fits_none)):
        p = fr["products"]
        a = np.array(p["area_cm2"])
        ax.scatter(a, p["yield"], s=np.sqrt(p["n_wafers"]) * 2, alpha=0.5, color="grey", label="product (size ~ wafers)")
        aa = np.linspace(a.min(), a.max(), 200)
        for m, col in zip(("poisson", "murphy", "seeds", "negbin"), ("C0", "C1", "C2", "C3")):
            prm = fr["fits"][m]["params"]
            f = ym.MODELS[m][0]
            args = [prm["D0"], prm["Y0"]] + ([prm["alpha"]] if m == "negbin" else [])
            ax.plot(aa, f(aa, *args), color=col, label=f"{m} (AIC {fr['fits'][m]['aic']:.1f})")
        ax.set_xlabel("die area A [cm$^2$] (assumed 300 mm wafer)")
        ax.set_ylabel("die yield")
        ax.set_title(fr["subset"], fontsize=10)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(paths.figure("yield_model_fits.png"), dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, fr in zip(axes, (fits_all, fits_none)):
        a = np.array(fr["products"]["area_cm2"])
        b = fr["best_by_aic"]
        ax.axhline(0, color="k", lw=0.8)
        ax.scatter(a, fr["fits"][b]["residuals"], s=12)
        ax.set_xlabel("die area A [cm$^2$]")
        ax.set_ylabel("observed - fitted yield")
        ax.set_title(f"residuals, best model = {b} ({fr['subset']})", fontsize=9)
    fig.tight_layout()
    fig.savefig(paths.figure("yield_model_residuals.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(w["die_yield"], bins=100, color="C0")
    ax.set_xlabel("die yield per wafer")
    ax.set_ylabel("wafers")
    ax.set_yscale("log")
    ax.set_title(f"WM-811K die yield per wafer (n = {len(w):,})")
    fig.tight_layout()
    fig.savefig(paths.figure("wafer_yield_hist.png"), dpi=120)
    plt.close(fig)
    print({k: (fits_all["fits"][k]["aic"], fits_none["fits"][k]["aic"], fits_none["fits"][k]["params"]) for k in fits_all["fits"]})
    print("best", fits_all["best_by_aic"], fits_none["best_by_aic"], "alpha", out["windowing"]["alpha_all_median"], out["windowing"]["alpha_none_median"])


if __name__ == "__main__":
    main()
