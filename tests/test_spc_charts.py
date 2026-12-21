import numpy as np
import pytest

from waferdmaic import spc


def test_xbar_r_limits_by_hand():
    x = np.array([[1, 2, 3, 4, 5], [2, 3, 4, 5, 6], [0, 2, 4, 6, 8]], float)
    xc, rc, info = spc.xbar_r(x)
    xbb = x.mean()  # 3.6667
    rbar = (4 + 4 + 8) / 3
    assert info["xbarbar"] == pytest.approx(xbb)
    assert info["rbar"] == pytest.approx(rbar)
    assert xc.ucl[0] == pytest.approx(xbb + 0.577 * rbar, abs=2e-3)
    assert xc.lcl[0] == pytest.approx(xbb - 0.577 * rbar, abs=2e-3)
    assert rc.ucl[0] == pytest.approx(2.114 * rbar, rel=5e-4)  # table D4 is rounded to 3 decimals
    assert rc.lcl[0] == 0


def test_phase1_limits_only_use_first_subgroups():
    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, (40, 4))
    x[20:] += 10
    xc, _, info = spc.xbar_r(x, phase1=20)
    assert abs(info["xbarbar"]) < 0.5
    assert all(v > xc.ucl[0] for v in xc.values[20:])


def test_p_chart_variable_limits():
    d = np.array([5, 10, 2])
    n = np.array([100, 200, 50])
    ch = spc.p_chart(d, n)
    pbar = 17 / 350
    assert ch.center == pytest.approx(pbar)
    np.testing.assert_allclose(ch.ucl, pbar + 3 * np.sqrt(pbar * (1 - pbar) / n))
    np.testing.assert_allclose(ch.lcl, np.clip(pbar - 3 * np.sqrt(pbar * (1 - pbar) / n), 0, None))


def test_u_chart_limits():
    c = np.array([10, 20, 30])
    n = np.array([5, 10, 10])
    ch = spc.u_chart(c, n)
    ubar = 60 / 25
    assert ch.center == pytest.approx(ubar)
    np.testing.assert_allclose(ch.ucl, ubar + 3 * np.sqrt(ubar / n))


def test_laney_widens_limits_for_overdispersed_data():
    rng = np.random.default_rng(1)
    n = np.full(200, 20000)
    p = rng.beta(20, 200, 200)  # lot-to-lot variation far beyond binomial
    d = rng.binomial(n, p)
    plain = spc.p_chart(d, n)
    laney = spc.p_chart(d, n, laney=True)
    assert (laney.ucl - laney.center).mean() > 5 * (plain.ucl - plain.center).mean()


def test_laney_p_and_u_limits_by_hand():
    d = np.array([10, 30, 15, 40, 20], float)
    n = np.array([200, 250, 220, 260, 230], float)
    pbar = d.sum() / n.sum()
    s = np.sqrt(pbar * (1 - pbar) / n)
    zz = (d / n - pbar) / s
    sigma_z = np.mean(np.abs(np.diff(zz))) / 1.128  # MR-bar / d2(2)
    np.testing.assert_allclose(spc.p_chart(d, n, laney=True).ucl, pbar + 3 * s * sigma_z)
    units = np.array([5, 6, 5, 7, 6], float)
    ubar = d.sum() / units.sum()
    su = np.sqrt(ubar / units)
    zu = (d / units - ubar) / su
    sz_u = np.mean(np.abs(np.diff(zu))) / 1.128
    np.testing.assert_allclose(spc.u_chart(d, units, laney=True).ucl, ubar + 3 * su * sz_u)


def test_laney_close_to_plain_for_binomial_data():
    rng = np.random.default_rng(2)
    n = np.full(500, 1000)
    d = rng.binomial(n, 0.05)
    ratio = spc.p_chart(d, n, laney=True).sigma[0] / spc.p_chart(d, n).sigma[0]
    assert ratio == pytest.approx(1.0, abs=0.1)


def test_i_mr_sigma_from_moving_range():
    x = np.array([10, 12, 11, 13, 12], float)
    ic, mc, info = spc.i_mr(x)
    mrbar = np.mean([2, 1, 2, 1])
    assert info["sigma"] == pytest.approx(mrbar / 1.128, abs=1e-3)
    assert ic.ucl[0] == pytest.approx(x.mean() + 3 * mrbar / 1.128, abs=5e-3)
    assert mc.ucl[0] == pytest.approx(3.267 * mrbar, abs=5e-3)


def test_capability_known_normal():
    rng = np.random.default_rng(3)
    x = rng.normal(10.0, 1.0, 20000)
    c = spc.capability(x, lsl=7.0, usl=16.0)
    assert c["Ppk"] == pytest.approx(1.0, abs=0.03)  # min((16-10)/3, (10-7)/3) = 1.0
    assert c["Ppk_percentile"] == pytest.approx(1.0, abs=0.1)
    assert c["normal_at_5pct"]


def test_capability_flags_skewed_data():
    rng = np.random.default_rng(4)
    x = 1 - rng.exponential(0.05, 5000)
    c = spc.capability(x, lsl=0.8, sigma_within=0.01)
    assert not c["normal_at_5pct"]
    assert c["Cpk"] > c["Ppk"]
