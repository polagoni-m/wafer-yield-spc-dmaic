"""Rule-based baseline: decision-list precedence and the threshold search."""
import numpy as np
import pandas as pd

from waferdmaic import rules
from waferdmaic.metrics import report
from waferdmaic.wafermap import CLASS_TO_ID, FEATURE_NAMES

# a quiet wafer: nothing failing, no cluster, no ring signal
QUIET = {name: 0.0 for name in FEATURE_NAMES}


def row(**kw):
    r = dict(QUIET)
    r.update(kw)
    return r


def frame(*rows):
    return pd.DataFrame(list(rows), columns=FEATURE_NAMES)


def cls(name):
    return CLASS_TO_ID[name]


# a compact (not elongated, well filled) cluster
BLOB = {"largest_comp_elong": 1.0, "largest_comp_fill": 0.8}


def test_each_rule_fires_on_its_own_signature():
    F = frame(
        row(),                                                              # none
        row(fail_frac=0.6, largest_comp_frac=0.6, **BLOB),                  # Near-full
        row(fail_frac=0.2, largest_comp_frac=0.05, **BLOB),                 # Random: many fails, no big cluster
        row(fail_frac=0.02, largest_comp_frac=0.02, largest_comp_elong=8.0, largest_comp_fill=0.1),  # Scratch
        row(fail_frac=0.05, largest_comp_frac=0.04, ring0=0.5, largest_comp_r=0.1, **BLOB),          # Center
        row(fail_frac=0.05, largest_comp_frac=0.04, ring1=0.3, ring2=0.3, largest_comp_r=0.4, **BLOB),  # Donut
        row(fail_frac=0.1, largest_comp_frac=0.08, ring4=0.4, outer_sector_min_over_max=0.6,
            largest_comp_r=0.9, **BLOB),                                    # Edge-Ring
        row(fail_frac=0.03, largest_comp_frac=0.03, ring4=0.4, outer_sector_min_over_max=0.05,
            largest_comp_r=0.85, **BLOB),                                   # Edge-Loc: at the edge, not uniform
        row(fail_frac=0.03, largest_comp_frac=0.03, largest_comp_r=0.5, **BLOB),  # Loc
    )
    expected = ["none", "Near-full", "Random", "Scratch", "Center", "Donut", "Edge-Ring", "Edge-Loc", "Loc"]
    assert rules.predict(F).tolist() == [cls(c) for c in expected]


def test_earlier_rules_take_precedence():
    # Near-full wins even if the map also looks like an edge ring and a scratch
    nf = row(fail_frac=0.7, largest_comp_frac=0.7, ring4=0.9, outer_sector_min_over_max=0.9,
             largest_comp_elong=9.0, largest_comp_fill=0.1)
    # an elongated sparse cluster near the centre is called Scratch before Center
    sc = row(fail_frac=0.05, largest_comp_frac=0.03, ring0=0.5, largest_comp_r=0.1,
             largest_comp_elong=6.0, largest_comp_fill=0.1)
    assert rules.predict(frame(nf, sc)).tolist() == [cls("Near-full"), cls("Scratch")]


def test_every_wafer_gets_a_valid_class():
    rng = np.random.default_rng(0)
    F = pd.DataFrame(rng.uniform(0, 1, size=(500, len(FEATURE_NAMES))), columns=FEATURE_NAMES)
    F["largest_comp_elong"] *= 10
    pred = rules.predict(F)
    assert pred.shape == (500,)
    assert pred.min() >= 0 and pred.max() < len(CLASS_TO_ID)


def test_thresholds_are_respected():
    F = frame(row(fail_frac=0.4, largest_comp_frac=0.4, **BLOB))
    assert rules.predict(F).tolist() != [cls("Near-full")]
    assert rules.predict(F, dict(rules.DEFAULT, nearfull_frac=0.35)).tolist() == [cls("Near-full")]


def test_tune_never_makes_training_macro_f1_worse():
    # labels come from shifted thresholds, so the default list is wrong on some rows and tuning can recover
    rng = np.random.default_rng(1)
    F = pd.DataFrame(rng.uniform(0, 1, size=(300, len(FEATURE_NAMES))), columns=FEATURE_NAMES)
    F["fail_frac"] *= 0.8
    F["largest_comp_elong"] *= 8
    truth = dict(rules.DEFAULT, nearfull_frac=0.65, center_r=0.45, edgeloc_r=0.5)
    y = rules.predict(F, truth)
    default_before = dict(rules.DEFAULT)
    th, history = rules.tune(F, y, rounds=2, grid_size=7)
    assert set(th) == set(rules.DEFAULT)
    assert len(history) == 3
    assert all(b >= a - 1e-12 for a, b in zip(history, history[1:]))
    assert report(y, rules.predict(F, th))["macro_f1"] == history[-1]
    assert history[-1] > history[0]
    assert rules.DEFAULT == default_before  # tuning works on a copy
