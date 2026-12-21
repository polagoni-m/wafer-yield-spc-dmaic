from pathlib import Path

import numpy as np
import pytest

from waferdmaic import rules
from waferdmaic.wafermap import CLASSES, FEATURE_NAMES, clean_label, die_counts, features, resample, window_counts

FIX = Path(__file__).parent / "fixtures" / "wm811k_sample.npz"


def disk(n=21, fail=None):
    yy, xx = np.mgrid[:n, :n]
    c = (n - 1) / 2
    m = np.where(np.hypot(yy - c, xx - c) <= c, 1, 0).astype(np.uint8)
    if fail is not None:
        m[(m == 1) & fail(yy, xx, c)] = 2
    return m


def test_clean_label():
    assert clean_label("Edge-Ring") == "Edge-Ring"
    assert clean_label(np.array([["Center"]], dtype=object)) == "Center"
    assert clean_label(np.array([0, 0], dtype=np.uint64)) is None
    assert clean_label(np.array([], dtype=object)) is None


def test_die_counts():
    m = np.array([[0, 1, 2], [1, 2, 2]])
    assert die_counts(m) == (5, 3)


@pytest.mark.parametrize("size", [8, 32, 64])
def test_resample_conserves_area_fractions(size):
    m = disk(37, fail=lambda y, x, c: x > c)
    img = resample(m, size)
    assert img.shape == (2, size, size)
    assert img[0].mean() == pytest.approx((m > 0).mean(), rel=1e-5)
    assert img[1].mean() == pytest.approx((m == 2).mean(), rel=1e-5)
    assert img.max() <= 1.0 + 1e-6


def test_center_vs_edge_ring_features():
    center = features(disk(41, fail=lambda y, x, c: np.hypot(y - c, x - c) < 0.25 * c))
    ring = features(disk(41, fail=lambda y, x, c: np.hypot(y - c, x - c) > 0.85 * c))
    f = dict(zip(FEATURE_NAMES, center))
    g = dict(zip(FEATURE_NAMES, ring))
    assert f["ring0"] > 0.9 and f["ring4"] == 0
    assert g["ring4"] > 0.5 and g["ring0"] == 0
    assert f["largest_comp_r"] < 0.1
    assert g["outer_sector_min_over_max"] > 0.8


def test_scratch_is_elongated():
    m = disk(41)
    for i in range(8, 32):
        m[i, i] = 2
    f = dict(zip(FEATURE_NAMES, features(m)))
    assert f["largest_comp_elong"] > 10
    assert f["largest_comp_fill"] < 0.1


def test_window_counts_by_hand():
    m = np.array([[1, 1, 1, 1], [1, 2, 1, 1], [0, 1, 1, 1], [1, 1, 1, 1]])
    c = window_counts(m)
    assert c[0].tolist() == [15, 14]   # 1x1 blocks: 15 dies, 14 good
    assert c[2].tolist() == [3, 2]     # 2x2 blocks: bottom-left block contains the off-wafer cell


def test_real_fixture_maps_load_and_classify():
    data = np.load(FIX)
    assert len(data.files) == 3 * len(CLASSES)
    import pandas as pd

    F = pd.DataFrame([features(data[k]) for k in data.files], columns=FEATURE_NAMES)
    pred = rules.predict(F)
    assert set(pred) <= set(range(len(CLASSES)))
    labels = [k.split("_")[1] for k in data.files]
    nf = [i for i, l in enumerate(labels) if l == "Near-full"]
    assert all(F.loc[i, "fail_frac"] > 0.3 for i in nf)
