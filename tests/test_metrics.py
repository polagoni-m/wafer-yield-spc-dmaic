import numpy as np
import pytest

from waferdmaic.metrics import decide, report


def test_report_small_example():
    y = np.array([0, 0, 1, 1, 8, 8, 8, 8])
    p = np.array([0, 1, 1, 1, 8, 8, 8, 0])
    r = report(y, p)
    pc = r["per_class"]
    assert pc["Center"]["recall"] == pytest.approx(0.5)
    assert pc["Center"]["precision"] == pytest.approx(0.5)
    assert pc["Donut"]["recall"] == pytest.approx(1.0)
    assert pc["Donut"]["precision"] == pytest.approx(2 / 3)
    assert pc["none"]["recall"] == pytest.approx(0.75)
    assert np.array(r["confusion"]).sum() == 8
    assert r["accuracy"] == pytest.approx(6 / 8)


def test_decide_threshold():
    proba = np.zeros((2, 9))
    proba[0, [3, 8]] = [0.3, 0.7]   # pattern score 0.3
    proba[1, [3, 8]] = [0.9, 0.1]   # pattern score 0.9
    assert decide(proba, 0.5).tolist() == [8, 3]
    assert decide(proba, 0.2).tolist() == [3, 3]
    assert decide(proba, 0.95).tolist() == [8, 8]
