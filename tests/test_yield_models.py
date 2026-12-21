import numpy as np
import pytest

from waferdmaic import yieldmodels as ym


def test_known_values_at_ad_equal_one():
    assert ym.poisson(1.0) == pytest.approx(np.exp(-1))            # 0.367879
    assert ym.murphy(1.0) == pytest.approx((1 - np.exp(-1)) ** 2)   # 0.399576
    assert ym.seeds(1.0) == pytest.approx(0.5)
    assert ym.negbin(1.0, 2.0) == pytest.approx(1 / 1.5**2)         # 0.444444


def test_limits():
    assert ym.murphy(0.0) == pytest.approx(1.0)
    assert ym.negbin(0.7, 1.0) == pytest.approx(ym.seeds(0.7))      # alpha = 1 -> Seeds
    assert ym.negbin(0.7, 1e7) == pytest.approx(ym.poisson(0.7), rel=1e-5)  # alpha -> inf -> Poisson
    # ordering for the same AD: Poisson is the most pessimistic, Seeds the most optimistic
    ad = 1.3
    assert ym.poisson(ad) < ym.murphy(ad) < ym.seeds(ad)


def test_small_ad_all_models_agree():
    ad = 1e-3
    vals = [ym.poisson(ad), ym.murphy(ad), ym.seeds(ad), ym.negbin(ad, 3.0)]
    assert max(vals) - min(vals) < 1e-5


@pytest.mark.parametrize("model", ["poisson", "murphy", "seeds"])
def test_fit_recovers_parameters(model):
    a = np.linspace(0.1, 3.0, 25)
    f = ym.MODELS[model][0]
    y = f(a, 0.4, 0.93)
    r = ym.fit(model, a, y)
    assert r["params"]["D0"] == pytest.approx(0.4, rel=1e-3)
    assert r["params"]["Y0"] == pytest.approx(0.93, rel=1e-3)
    assert r["rmse"] < 1e-6


def test_fit_negbin_recovers_alpha():
    a = np.linspace(0.1, 6.0, 40)
    y = ym.MODELS["negbin"][0](a, 0.5, 0.95, 1.7)
    r = ym.fit("negbin", a, y)
    assert r["params"]["alpha"] == pytest.approx(1.7, rel=1e-2)
    assert r["params"]["D0"] == pytest.approx(0.5, rel=1e-2)


def test_aic_prefers_true_model():
    rng = np.random.default_rng(0)
    a = np.linspace(0.2, 5, 60)
    y = ym.MODELS["seeds"][0](a, 0.6, 1.0) + rng.normal(0, 0.003, a.size)
    aics = {m: ym.fit(m, a, y)["aic"] for m in ("poisson", "murphy", "seeds")}
    assert min(aics, key=aics.get) == "seeds"


def test_poisson_density_inverts_poisson():
    assert ym.poisson_density(np.exp(-0.5), 2.0) == pytest.approx(0.25)


def test_window_fit_recovers_alpha():
    m = np.array([1, 2, 4, 6, 9, 16], float)
    y = (1 + m * 0.05 / 1.3) ** -1.3
    r = ym.fit_window_negbin(m, y)
    assert r["alpha"] == pytest.approx(1.3, rel=1e-3)
    assert r["lambda_per_die"] == pytest.approx(0.05, rel=1e-3)
