"""Step 3: SPC on lots formed from WM-811K lot names, for the single most common product
(die count) so that every chart compares like with like.

* X-bar / R chart: per-wafer Poisson-equivalent defect density, subgroup = 5 randomly chosen wafers
  of a lot (seeded), retrospective Phase I limits computed from all lots.
* p-chart: fraction of failing dies per lot (n = dies inspected in the lot), plus Laney p'.
* u-chart: failing dies per wafer (inspection unit = one wafer), plus Laney u'.
* Western Electric rules 1-4 on every chart.
* Cpk / Ppk of per-wafer die yield against a stated lower spec limit, with normality checks.

Assumption: lot number order is used as a proxy for time order (WM-811K has no timestamps).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from waferdmaic import paths, spc  # noqa: E402

SUBGROUP_N = 5
MIN_LOT_WAFERS = 20  # charts use full lots only; partial lots are reported separately
# Lot-mean defect density of this product is bimodal: about half of the full lots show ~1 failing die
# per wafer.  The two strata are separated by an empty gap, so they are charted separately
# (stratification) instead of being mixed into one chart.
STRATUM_SPLIT_D = 0.05
PHASE1_LOTS = None  # retrospective Phase I: limits from all lots
SEED = 7
YIELD_LSL = 0.80  # stated spec: a wafer must reach >= 80 % die yield


def plot_chart(ax, ch: spc.Chart, viol: dict, title: str, ylabel: str):
    x = np.arange(len(ch.values))
    ax.plot(x, ch.values, lw=0.7, marker=".", ms=3, color="C0")
    ax.plot(x, ch.ucl, color="C3", lw=0.8, drawstyle="steps-mid")
    ax.plot(x, ch.lcl, color="C3", lw=0.8, drawstyle="steps-mid")
    ax.axhline(ch.center, color="k", lw=0.8)
    r1 = viol.get(1, [])
    ax.scatter(np.array(r1, int), np.asarray(ch.values)[r1], color="C3", s=14, zorder=3, label=f"rule 1 ({len(r1)})")
    others = sorted(set(viol.get(2, []) + viol.get(3, []) + viol.get(4, [])) - set(r1))
    ax.scatter(np.array(others, int), np.asarray(ch.values)[others], color="C1", s=10, zorder=3, label=f"rules 2-4 only ({len(others)})")
    ax.set_title(title, fontsize=9)
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=7, loc="upper right")


def summarize(ch: spc.Chart, viol: dict) -> dict:
    d = {f"rule{k}_count": len(v) for k, v in viol.items()}
    d["points"] = int(len(ch.values))
    d["center"] = float(ch.center)
    d["points_out_of_control_any_rule"] = int(len(set().union(*map(set, viol.values()))))
    d["fraction_beyond_3sigma"] = float(len(viol[1]) / len(ch.values))
    return d


def main():
    work = paths.work_dir()
    w = pd.read_parquet(work / "wafers.parquet").merge(pd.read_parquet(work / "wafer_yield.parquet"), on="wafer_id")
    product = int(w["die_size"].value_counts().idxmax())
    p_all = w[w["die_size"] == product].sort_values(["lot_id", "wafer_index"])
    size = p_all.groupby("lot_id")["wafer_id"].transform("size")
    partial = p_all[size < MIN_LOT_WAFERS]
    p = p_all[size >= MIN_LOT_WAFERS]
    lot_d_all = p_all.groupby("lot_id")["defect_density_cm2"].mean()
    full_ids = set(p["lot_id"].unique())
    is_full = lot_d_all.index.isin(list(full_ids))
    lot_d_full = p.groupby("lot_id")["defect_density_cm2"].mean()
    low_ids = lot_d_full.index[lot_d_full < STRATUM_SPLIT_D]
    gap = (float(lot_d_full[lot_d_full < STRATUM_SPLIT_D].max()), float(lot_d_full[lot_d_full >= STRATUM_SPLIT_D].min()))
    low = p[p["lot_id"].isin(low_ids)]
    p = p[~p["lot_id"].isin(low_ids)]
    lots = p.groupby("lot_id")
    rng = np.random.default_rng(SEED)

    # X-bar / R on defect density
    eligible = [lid for lid, g in lots if len(g) >= SUBGROUP_N]
    sub_d, sub_y = [], []
    for lid in eligible:
        g = lots.get_group(lid)
        pick = rng.choice(len(g), SUBGROUP_N, replace=False)
        sub_d.append(g["defect_density_cm2"].to_numpy()[pick])
        sub_y.append(g["die_yield"].to_numpy()[pick])
    sub_d = np.array(sub_d)
    sub_y = np.array(sub_y)
    xc, rc, info = spc.xbar_r(sub_d, phase1=PHASE1_LOTS)
    vx = spc.western_electric(xc.values, xc.center, xc.sigma)
    vr = spc.western_electric(rc.values, rc.center, rc.sigma)

    # individuals / moving-range chart on lot-mean defect density (between-lot view)
    lot_mean_d = lots["defect_density_cm2"].mean().to_numpy()
    ic, mc, iinfo = spc.i_mr(lot_mean_d, phase1=PHASE1_LOTS)
    vi = spc.western_electric(ic.values, ic.center, ic.sigma)

    # p and u charts on full lots
    agg = lots.agg(dies=("n_dies", "sum"), fails=("n_fail", "sum"), wafers=("wafer_id", "size")).reset_index()
    pc = spc.p_chart(agg["fails"], agg["dies"])
    pl = spc.p_chart(agg["fails"], agg["dies"], laney=True)
    uc = spc.u_chart(agg["fails"], agg["wafers"])
    ul = spc.u_chart(agg["fails"], agg["wafers"], laney=True)
    charts = {"p": pc, "p_laney": pl, "u": uc, "u_laney": ul}
    viols = {k: spc.western_electric(c.values, c.center, c.sigma) for k, c in charts.items()}

    # capability of per-wafer yield; within sigma from R-bar/d2 of the same lot subgroups
    _, ry, infoy = spc.xbar_r(sub_y)
    cap = spc.capability(p["die_yield"].to_numpy(), lsl=YIELD_LSL, sigma_within=infoy["sigma_within"])

    out = {
        "product_die_count": product,
        "n_wafers": int(len(p)),
        "n_lots": int(agg.shape[0]),
        "assumptions": {
            "time_order": "lot number order used as proxy for time",
            "subgroup_n": SUBGROUP_N,
            "min_wafers_per_lot": MIN_LOT_WAFERS,
            "phase1_lots": PHASE1_LOTS,
            "subgroup_sampling_seed": SEED,
            "yield_lsl": YIELD_LSL,
        },
        "xbar_r": {
            "constants": {k: info[k] for k in ("n", "A2", "D3", "D4", "d2", "d3")},
            "xbarbar": info["xbarbar"],
            "rbar": info["rbar"],
            "sigma_within": info["sigma_within"],
            "xbar_ucl": float(xc.ucl[0]),
            "xbar_lcl": float(xc.lcl[0]),
            "r_ucl": float(rc.ucl[0]),
            "r_lcl": float(rc.lcl[0]),
            "n_subgroups": int(len(sub_d)),
            "xbar_signals": summarize(xc, vx),
            "r_signals": summarize(rc, vr),
        },
        "i_mr_lot_mean_density": {
            "center": iinfo["center"],
            "mrbar": iinfo["mrbar"],
            "sigma": iinfo["sigma"],
            "ucl": float(ic.ucl[0]),
            "lcl": float(ic.lcl[0]),
            "signals": summarize(ic, vi),
        },
        "lot_screen": {
            "min_wafers_per_lot": MIN_LOT_WAFERS,
            "lots_total": int(len(lot_d_all)),
            "lots_full": int(is_full.sum()),
            "lots_partial": int((~is_full).sum()),
            "wafers_in_partial_lots": int(len(partial)),
            "mean_lot_density_full": float(lot_d_all[is_full].mean()),
            "mean_lot_density_partial": float(lot_d_all[~is_full].mean()),
            "median_lot_density_full": float(lot_d_all[is_full].median()),
            "median_lot_density_partial": float(lot_d_all[~is_full].median()),
            "stratum_split_density": STRATUM_SPLIT_D,
            "full_lots_low_fail_stratum": int(len(low_ids)),
            "full_lots_main_stratum": int(p["lot_id"].nunique()),
            "low_fail_stratum_frac": float(len(low_ids) / len(lot_d_full)),
            "low_fail_stratum_mean_fails_per_wafer": float(low["n_fail"].mean()),
            "main_stratum_mean_fails_per_wafer": float(p["n_fail"].mean()),
            "gap_between_strata": list(gap),
        },
        "variance_split_density": {
            "sigma_within_lot_from_rbar": info["sigma_within"],
            "sigma_of_subgroup_means": float(sub_d.mean(axis=1).std(ddof=1)),
            "expected_sigma_of_means_if_only_within": float(info["sigma_within"] / np.sqrt(SUBGROUP_N)),
        },
        "attribute_charts": {k: summarize(c, viols[k]) for k, c in charts.items()},
        "laney_sigma_z": {
            "p": float(pl.sigma[0] / pc.sigma[0]),
            "u": float(ul.sigma[0] / uc.sigma[0]),
        },
        "capability_die_yield": cap,
    }
    paths.write_json("spc.json", out)

    lots_lbl = agg["lot_id"].astype(str).tolist()
    pd.DataFrame({"lot_id": agg["lot_id"], "wafers": agg["wafers"], "dies": agg["dies"], "fails": agg["fails"],
                  "p": pc.values, "p_ucl": pc.ucl, "p_lcl": pc.lcl, "p_laney_ucl": pl.ucl, "p_laney_lcl": pl.lcl,
                  "u": uc.values, "u_ucl": uc.ucl, "u_laney_ucl": ul.ucl}).to_csv(paths.RESULTS / "spc_lot_series.csv", index=False)

    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True)
    plot_chart(axes[0], xc, vx, f"X-bar chart, defect density (product {product} dies/wafer, n={SUBGROUP_N}, limits from all lots)", "D [defects/cm$^2$]")
    plot_chart(axes[1], rc, vr, "R chart", "range")
    axes[1].set_xlabel("lot (lot-number order)")
    fig.tight_layout()
    fig.savefig(paths.figure("spc_xbar_r.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(12, 3.5))
    plot_chart(ax, ic, vi, f"Individuals chart of lot-mean defect density (sigma from moving range, limits from all lots)", "D [defects/cm$^2$]")
    ax.set_xlabel("lot (lot-number order)")
    fig.tight_layout()
    fig.savefig(paths.figure("spc_imr_lot_mean.png"), dpi=120)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 6.5), sharex=True)
    for ax, k, yl in zip(axes.ravel(), ("p", "p_laney", "u", "u_laney"),
                         ("fraction failing dies", "fraction failing dies", "failing dies / wafer", "failing dies / wafer")):
        plot_chart(ax, charts[k], viols[k], f"{k}-chart per lot", yl)
    fig.tight_layout()
    fig.savefig(paths.figure("spc_p_u_charts.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(p["die_yield"], bins=80, color="C0")
    ax.axvline(YIELD_LSL, color="C3", label=f"LSL = {YIELD_LSL}")
    ax.set_xlabel("die yield per wafer")
    ax.set_ylabel("wafers")
    ax.set_title(f"Product {product}: Cpk {cap['Cpk']:.2f}, Ppk {cap['Ppk']:.2f}, percentile Ppk {cap['Ppk_percentile']:.2f}", fontsize=9)
    ax.legend()
    fig.tight_layout()
    fig.savefig(paths.figure("capability_die_yield.png"), dpi=120)
    plt.close(fig)
    print(out["i_mr_lot_mean_density"], out["variance_split_density"])
    print(out["xbar_r"]["xbar_signals"], out["attribute_charts"], {k: cap[k] for k in ("Cpk", "Ppk", "Ppk_percentile", "normal_at_5pct")})


if __name__ == "__main__":
    main()
