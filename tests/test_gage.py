"""ANOVA Gage R&R checked against a published worked example: the gasket-thickness study
(10 parts x 3 operators x 2 trials) in the SAS/QC User's Guide, "Gauge Repeatability and Reproducibility"
example, Output A.3.2 (variance-component method, 5.15-sigma study variation):
EV 0.18509, AV 0.15553, IV 0.24340, PV 0.99282."""
import numpy as np
import pytest

from waferdmaic.gage import anova_gage_rr

GEORGE = [(0.65, 0.60), (1.00, 1.00), (0.85, 0.80), (0.85, 0.95), (0.55, 0.45),
          (1.00, 1.00), (0.95, 0.95), (0.85, 0.80), (1.00, 1.00), (0.60, 0.70)]
JANE = [(0.55, 0.55), (1.05, 0.95), (0.80, 0.75), (0.80, 0.75), (0.40, 0.40),
        (1.00, 1.05), (0.95, 0.90), (0.75, 0.70), (1.00, 0.95), (0.55, 0.50)]
ROBERT = [(0.50, 0.55), (1.05, 1.00), (0.80, 0.80), (0.80, 0.80), (0.45, 0.50),
          (1.00, 1.05), (0.95, 0.95), (0.80, 0.80), (1.05, 1.05), (0.85, 0.80)]
Y = np.stack([np.array(GEORGE), np.array(JANE), np.array(ROBERT)], axis=1)  # (parts, operators, trials)


def test_matches_sas_published_variance_components():
    g = anova_gage_rr(Y, k_sigma=5.15)
    sv = g["study_var"]
    assert not g["interaction_pooled"]  # interaction is significant in this data set
    assert sv["Repeatability"] == pytest.approx(0.18509, abs=5e-5)   # EV
    assert sv["Operator"] == pytest.approx(0.15553, abs=5e-5)        # AV
    assert sv["Part*Operator"] == pytest.approx(0.24340, abs=5e-5)   # IV
    assert sv["Part-to-Part"] == pytest.approx(0.99282, abs=5e-5)    # PV


def test_ndc_sas_example():
    # ndc = floor(1.41 * PV / GRR); GRR = sqrt(EV^2 + AV^2 + IV^2) = 0.3431, PV = 0.9928 -> 1.41 * 2.894 = 4.08
    assert anova_gage_rr(Y)["ndc"] == 4


def test_ndc_uses_part_over_gage_ratio():
    rng = np.random.default_rng(5)
    y = np.linspace(0, 1, 10)[:, None, None] + rng.normal(0, 0.20, (10, 3, 3))
    g = anova_gage_rr(y)
    v = g["variance"]
    expected = int(np.floor(1.41 * np.sqrt(v["Part-to-Part"] / v["Total Gage R&R"])))
    assert g["ndc"] == expected
    # the data are chosen so that the common mistakes give a different answer
    assert expected != int(np.floor(1.41 * np.sqrt(v["Total Variation"] / v["Total Gage R&R"])))
    assert expected != int(np.floor(np.sqrt(v["Part-to-Part"] / v["Total Gage R&R"])))


def test_anova_sums_of_squares_add_up():
    g = anova_gage_rr(Y)
    a = g["anova"]
    total = a["Part"]["SS"] + a["Operator"]["SS"] + a["Part*Operator"]["SS"] + a["Repeatability"]["SS"]
    assert total == pytest.approx(a["Total"]["SS"])
    assert a["Total"]["df"] == 59


def test_perfect_gauge_has_zero_grr():
    parts = np.linspace(0, 1, 10)
    y = np.repeat(np.repeat(parts[:, None, None], 3, axis=1), 3, axis=2)
    g = anova_gage_rr(y)
    assert g["variance"]["Total Gage R&R"] == pytest.approx(0.0, abs=1e-12)
    assert g["pct_study_var"]["Part-to-Part"] == pytest.approx(100.0)


def test_pure_noise_pools_interaction():
    rng = np.random.default_rng(0)
    parts = np.linspace(0, 10, 10)
    y = parts[:, None, None] + rng.normal(0, 0.1, (10, 3, 3))
    g = anova_gage_rr(y)
    assert g["interaction_pooled"]
    assert g["ndc"] >= 5
