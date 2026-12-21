"""Control-chart constants computed from the range distribution must match the printed table
(Montgomery, Introduction to Statistical Quality Control, Appendix Table VI)."""
import pytest

from waferdmaic.spc import xbar_r_constants

#      n:  A2     D3     D4     d2     d3
TABLE = {
    2: (1.880, 0.000, 3.267, 1.128, 0.853),
    3: (1.023, 0.000, 2.574, 1.693, 0.888),
    4: (0.729, 0.000, 2.282, 2.059, 0.880),
    5: (0.577, 0.000, 2.114, 2.326, 0.864),
    6: (0.483, 0.000, 2.004, 2.534, 0.848),
    7: (0.419, 0.076, 1.924, 2.704, 0.833),
    8: (0.373, 0.136, 1.864, 2.847, 0.820),
    9: (0.337, 0.184, 1.816, 2.970, 0.808),
    10: (0.308, 0.223, 1.777, 3.078, 0.797),
}


@pytest.mark.parametrize("n", sorted(TABLE))
def test_constants_match_textbook(n):
    c = xbar_r_constants(n)
    a2, d3_, d4, d2, d3 = TABLE[n]
    assert c["A2"] == pytest.approx(a2, abs=1.5e-3)
    assert c["D3"] == pytest.approx(d3_, abs=1.5e-3)
    assert c["D4"] == pytest.approx(d4, abs=1.5e-3)
    assert c["d2"] == pytest.approx(d2, abs=1e-3)
    assert c["d3"] == pytest.approx(d3, abs=1e-3)
