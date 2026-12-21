"""2^k effects and ANOVA against a hand-computed example: Montgomery, Design and Analysis of
Experiments, Example 6.1 (2^2, n = 3). Treatment totals (1)=80, a=100, b=60, ab=90.
Hand calculation: A = (100 + 90 - 80 - 60)/(2*3) = 8.333, B = (60 + 90 - 80 - 100)/6 = -5.000,
AB = (90 + 80 - 100 - 60)/6 = 1.667; SS_A = 50^2/12 = 208.33, SS_B = 30^2/12 = 75.00,
SS_AB = 10^2/12 = 8.33, SS_T = 9398 - 330^2/12 = 323.00, SS_E = 31.33 (8 df)."""
import numpy as np
import pytest

from waferdmaic import doe

Y = np.array([[28, 25, 27], [36, 32, 32], [18, 19, 23], [31, 30, 29]], float)  # (1), a, b, ab


def test_standard_order():
    d = doe.full_factorial(3)
    assert d.shape == (8, 3)
    assert d[:4, 0].tolist() == [-1, 1, -1, 1]
    assert d[:4, 1].tolist() == [-1, -1, 1, 1]
    assert d[:, 2].tolist() == [-1] * 4 + [1] * 4


def test_effects_and_anova_match_hand_calculation():
    r = doe.analyze(doe.full_factorial(2), Y)
    assert r["effects"]["A"] == pytest.approx(8.3333, abs=1e-4)
    assert r["effects"]["B"] == pytest.approx(-5.0)
    assert r["effects"]["A*B"] == pytest.approx(1.6667, abs=1e-4)
    a = r["anova"]
    assert a["A"]["SS"] == pytest.approx(208.333, abs=1e-3)
    assert a["B"]["SS"] == pytest.approx(75.0)
    assert a["A*B"]["SS"] == pytest.approx(8.333, abs=1e-3)
    assert a["Error"]["SS"] == pytest.approx(31.333, abs=1e-3)
    assert a["Error"]["df"] == 8
    assert a["Total"]["SS"] == pytest.approx(323.0)
    assert a["A"]["F"] == pytest.approx(208.333 / (31.333 / 8), rel=1e-4)
    assert a["A"]["p"] < 0.001 and a["A*B"]["p"] > 0.1


def test_three_factor_terms():
    names = [t for t, _ in doe.effect_terms(3)]
    assert names == ["A", "B", "C", "A*B", "A*C", "B*C", "A*B*C"]
