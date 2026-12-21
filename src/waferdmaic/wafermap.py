"""Wafer-map primitives: label cleaning, area-weighted resampling, density features, windowing counts.

WM-811K map encoding: 0 = no die (outside wafer), 1 = passing die, 2 = failing die.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc", "Near-full", "Random", "Scratch", "none"]
PATTERNS = CLASSES[:-1]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

N_RINGS = 5
N_SECTORS = 8


def clean_label(v) -> str | None:
    """WM-811K stores labels as str for labelled wafers and an empty/zero array otherwise."""
    if isinstance(v, str):
        return v
    if isinstance(v, np.ndarray) and v.size == 1:
        x = v.reshape(-1)[0]
        return x if isinstance(x, str) else None
    if isinstance(v, (list, tuple)) and len(v) == 1:
        return clean_label(np.asarray(v))
    return None


def die_counts(m: np.ndarray) -> tuple[int, int]:
    """Return (dies on wafer, failing dies)."""
    return int(np.count_nonzero(m)), int(np.count_nonzero(m == 2))


def _axis_weights(n_src: int, n_dst: int) -> np.ndarray:
    """Overlap-length matrix (n_dst x n_src) mapping source cells onto target cells, rows sum to 1."""
    edges_s = np.linspace(0.0, 1.0, n_src + 1)
    edges_d = np.linspace(0.0, 1.0, n_dst + 1)
    lo = np.maximum(edges_d[:-1, None], edges_s[None, :-1])
    hi = np.minimum(edges_d[1:, None], edges_s[None, 1:])
    w = np.clip(hi - lo, 0.0, None)
    return w / w.sum(axis=1, keepdims=True)


def resample(m: np.ndarray, size: int) -> np.ndarray:
    """Area-weighted resampling to a (2, size, size) float32 image.

    Channel 0: fraction of the target pixel covered by dies; channel 1: covered by failing dies.
    Works for both down- and up-sampling, so small fail clusters are never dropped.
    """
    ry = _axis_weights(m.shape[0], size)
    rx = _axis_weights(m.shape[1], size)
    wafer = (m > 0).astype(np.float64)
    fail = (m == 2).astype(np.float64)
    return np.stack([ry @ wafer @ rx.T, ry @ fail @ rx.T]).astype(np.float32)


FEATURE_NAMES = (
    ["fail_frac"]
    + [f"ring{i}" for i in range(N_RINGS)]
    + [f"sector{i}" for i in range(N_SECTORS)]
    + [
        "outer_sector_min_over_max",
        "sector_max_over_mean",
        "n_components",
        "largest_comp_frac",
        "largest_comp_r",
        "largest_comp_elong",
        "largest_comp_fill",
        "largest_comp_size",
    ]
)


def features(m: np.ndarray) -> np.ndarray:
    """Radial / angular failing-die densities plus largest-cluster geometry, on the full-resolution map."""
    die = m > 0
    fail = m == 2
    n_die = max(int(die.sum()), 1)
    yy, xx = np.nonzero(die)
    cy, cx = yy.mean(), xx.mean()
    gy, gx = np.mgrid[0 : m.shape[0], 0 : m.shape[1]]
    dy, dx = gy - cy, gx - cx
    r = np.hypot(dy, dx)
    rmax = max(r[die].max(), 1.0)
    rn = r / rmax
    ang = (np.arctan2(dy, dx) + np.pi) / (2 * np.pi)  # 0..1

    out = [fail.sum() / n_die]
    ring_idx = np.minimum((rn * N_RINGS).astype(int), N_RINGS - 1)
    for i in range(N_RINGS):
        sel = die & (ring_idx == i)
        out.append(fail[sel].mean() if sel.any() else 0.0)
    sec_idx = np.minimum((ang * N_SECTORS).astype(int), N_SECTORS - 1)
    sec = []
    outer_sec = []
    for i in range(N_SECTORS):
        sel = die & (sec_idx == i)
        sec.append(fail[sel].mean() if sel.any() else 0.0)
        sel_o = sel & (rn > 0.8)
        outer_sec.append(fail[sel_o].mean() if sel_o.any() else 0.0)
    out += sec
    omax = max(outer_sec)
    out.append(min(outer_sec) / omax if omax > 0 else 0.0)
    smean = np.mean(sec)
    out.append(max(sec) / smean if smean > 0 else 0.0)

    lab, n = ndimage.label(fail, structure=np.ones((3, 3), dtype=int))
    out.append(float(n))
    if n:
        sizes = np.bincount(lab.ravel())[1:]
        k = int(np.argmax(sizes)) + 1
        py, px = np.nonzero(lab == k)
        size = len(py)
        out.append(size / n_die)
        out.append(float(np.hypot(py.mean() - cy, px.mean() - cx) / rmax))
        if size >= 3:
            cov = np.cov(np.vstack([py, px]))
            ev = np.sort(np.linalg.eigvalsh(cov))
            out.append(float(np.sqrt(ev[1] / max(ev[0], 1e-3))))
        else:
            out.append(1.0)
        h = py.max() - py.min() + 1
        w = px.max() - px.min() + 1
        out.append(size / float(h * w))
        out.append(float(size))
    else:
        out += [0.0, 0.0, 1.0, 0.0, 0.0]
    return np.asarray(out, dtype=np.float32)


WINDOWS = [(1, 1), (1, 2), (2, 2), (2, 3), (3, 3), (4, 4)]


def window_counts(m: np.ndarray) -> np.ndarray:
    """Non-overlapping block tiling for the windowing (quadrat) method.

    For each block shape (a x b) returns [n_full_blocks, n_clean_blocks]: blocks lying entirely on
    dies, and those among them with zero failing dies. Shape (len(WINDOWS), 2).
    """
    die = m > 0
    fail = m == 2
    res = np.zeros((len(WINDOWS), 2), dtype=np.int64)
    for k, (a, b) in enumerate(WINDOWS):
        H = (m.shape[0] // a) * a
        W = (m.shape[1] // b) * b
        if H == 0 or W == 0:
            continue
        d = die[:H, :W].reshape(H // a, a, W // b, b).all(axis=(1, 3))
        f = fail[:H, :W].reshape(H // a, a, W // b, b).any(axis=(1, 3))
        res[k, 0] = d.sum()
        res[k, 1] = (d & ~f).sum()
    return res
