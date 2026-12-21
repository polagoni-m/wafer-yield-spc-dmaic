"""Rule-based wafer-pattern classifier: radial/angular density and cluster-geometry features plus thresholds.

The rules are an ordered decision list written by hand; only the numeric thresholds are tuned
(coordinate search on the training split, objective = macro-F1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from waferdmaic.metrics import report
from waferdmaic.wafermap import CLASS_TO_ID

DEFAULT = {
    "nearfull_frac": 0.50,
    "min_cluster": 0.010,
    "random_frac": 0.15,
    "random_cluster": 0.30,
    "scratch_elong": 4.0,
    "scratch_fill": 0.25,
    "center_ring0": 0.30,
    "center_r": 0.25,
    "donut_ring": 0.20,
    "donut_ring0_max": 0.20,
    "edge_ring": 0.25,
    "edge_ring_uniform": 0.35,
    "edgeloc_r": 0.70,
}

ORDER = ["Near-full", "none(small)", "Random", "Scratch", "Center", "Donut", "Edge-Ring", "Edge-Loc", "Loc", "none"]


def predict(F: pd.DataFrame, th: dict = DEFAULT) -> np.ndarray:
    """Return class ids (see wafermap.CLASSES) for a feature frame from wafermap.features."""
    n = len(F)
    out = np.full(n, -1, dtype=np.int64)

    def assign(mask, cls):
        m = (out < 0) & np.asarray(mask)
        out[m] = CLASS_TO_ID[cls]

    ff = F["fail_frac"].to_numpy()
    lc = F["largest_comp_frac"].to_numpy()
    cr = F["largest_comp_r"].to_numpy()
    r0, r1, r2, r4 = (F[f"ring{i}"].to_numpy() for i in (0, 1, 2, 4))
    assign(ff >= th["nearfull_frac"], "Near-full")
    assign((lc < th["min_cluster"]) & (ff < th["random_frac"]), "none")
    assign((ff >= th["random_frac"]) & (lc < th["random_cluster"]), "Random")
    assign((F["largest_comp_elong"] >= th["scratch_elong"]) & (F["largest_comp_fill"] <= th["scratch_fill"]), "Scratch")
    assign((r0 >= th["center_ring0"]) & (cr <= th["center_r"]), "Center")
    assign(((r1 + r2) / 2 >= th["donut_ring"]) & (r0 < th["donut_ring0_max"]), "Donut")
    assign((r4 >= th["edge_ring"]) & (F["outer_sector_min_over_max"] >= th["edge_ring_uniform"]), "Edge-Ring")
    assign(cr >= th["edgeloc_r"], "Edge-Loc")
    assign(lc >= th["min_cluster"], "Loc")
    out[out < 0] = CLASS_TO_ID["none"]
    return out


def tune(F: pd.DataFrame, y: np.ndarray, rounds: int = 3, grid_size: int = 15) -> tuple[dict, list]:
    """Coordinate search: each threshold in turn is set to the grid value that maximises macro-F1."""
    th = dict(DEFAULT)
    history = [report(y, predict(F, th))["macro_f1"]]
    grids = {k: np.unique(np.round(np.geomspace(max(v / 5, 1e-3), v * 4, grid_size), 4)) for k, v in DEFAULT.items()}
    grids["edge_ring_uniform"] = np.round(np.linspace(0.0, 0.9, grid_size), 3)
    grids["edgeloc_r"] = np.round(np.linspace(0.3, 0.95, grid_size), 3)
    grids["center_r"] = np.round(np.linspace(0.05, 0.6, grid_size), 3)
    for _ in range(rounds):
        for k, g in grids.items():
            best_v, best_s = th[k], -1.0
            for v in g:
                t2 = dict(th, **{k: float(v)})
                s = report(y, predict(F, t2))["macro_f1"]
                if s > best_s:
                    best_v, best_s = float(v), s
            th[k] = best_v
        history.append(best_s)
    return th, history
