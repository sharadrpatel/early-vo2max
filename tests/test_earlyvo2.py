import copy

import numpy as np
import pandas as pd
import pytest

from earlyvo2.data import Test, despike, end_of_ramp, rolling_mean
from earlyvo2.features import cutoff_index, early_features, learn_priors, window
from earlyvo2.kinetics import Prior, fit, lag
from earlyvo2.model import Blend


def ramp_test(seed=0, tau=30.0, slope=3.2, hr_slope=9.0, noise=1.0, seconds=900):
    rng = np.random.default_rng(seed)
    t = np.cumsum(rng.uniform(1.0, 2.5, 700))
    t = t[t < seconds]
    speed = np.where(t < 180, 5.0, 7.0 + (t - 180) / 60)
    run = (speed >= 7).astype(float)
    vo2 = lag(t, 3.5 + slope * speed + 2.0 * run, tau) + rng.normal(0, noise, len(t))
    hr = lag(t, 55 + hr_slope * speed + 5 * run, tau) + rng.normal(0, noise, len(t))
    kg = 70.0
    return Test(f"s{seed}", seed, {"age": 30, "weight": kg, "height": 175, "female": 0}, t, speed, hr, vo2 * kg,
                vo2 * kg * 0.9, vo2 * kg * 0.025, np.full(len(t), 30.0), 50.0, 190.0, 1.1)


def test_lag_matches_the_analytic_step_response():
    t = np.linspace(0, 100, 57)
    u = np.r_[0.0, np.ones(56)]
    y = lag(t, u, 20.0)
    assert np.allclose(y[1:], 1 - np.exp(-(t[1:] - t[1]) / 20.0))


def test_fit_recovers_known_kinetics():
    x = ramp_test()
    f = fit(x.t, x.speed, x.vo2 / 70)
    assert f.tau == pytest.approx(30, rel=0.15)
    assert f.b1 == pytest.approx(3.2, rel=0.05)


def test_prior_stabilises_short_windows():
    """On a few minutes of running, the prior should cut the error in the speed slope."""
    others = [ramp_test(s, slope=3.2 + 0.2 * np.random.default_rng(s).normal()) for s in range(20, 50)]
    prior = Prior.from_fits([fit(o.t, o.speed, o.vo2 / 70) for o in others])
    plain, shrunk = [], []
    for s in range(12):
        x = ramp_test(s)
        m = x.t < 270  # 90 s of running
        plain.append(abs(fit(x.t[m], x.speed[m], x.vo2[m] / 70).b1 - 3.2))
        shrunk.append(abs(fit(x.t[m], x.speed[m], x.vo2[m] / 70, prior).b1 - 3.2))
    assert np.mean(shrunk) < 0.5 * np.mean(plain)


def test_features_never_look_past_the_cutoff():
    """Corrupting everything after the cutoff must not change a single feature."""
    pop = [ramp_test(s) for s in range(20, 40)]
    priors = learn_priors([(fit(o.t, o.speed, o.hr), fit(o.t, o.speed, o.vo2 / 70)) for o in pop])
    x = ramp_test(3)
    i = window(x, 0.8)
    y = copy.deepcopy(x)
    for name in ("hr", "vo2", "vco2", "ve", "rr", "speed"):
        getattr(y, name)[i + 1:] = 1.0
    assert window(y, 0.8) == i
    a, b = early_features(x, i, priors), early_features(y, i, priors)
    assert {k: v for k, v in a.items()} == pytest.approx(b)


def test_cutoff_uses_predicted_not_measured_maximum():
    x = ramp_test()
    i = cutoff_index(x, 0.8)
    x.hrmax = 250.0
    assert cutoff_index(x, 0.8) == i


def test_rolling_mean_is_time_weighted():
    t = np.array([0.0, 10, 11, 12, 13, 30])
    assert rolling_mean(t, np.full(6, 7.0), 10)[-1] == pytest.approx(7)
    assert np.isnan(rolling_mean(t, t, 20.0)[2])


def test_despike_removes_a_glitch_but_keeps_a_trend():
    x = np.linspace(100, 180, 200)
    y = x.copy()
    y[80] = 20
    assert np.abs(despike(y) - x).max() < 3


def test_end_of_ramp_drops_recovery():
    assert end_of_ramp(np.array([5, 6, 7, 8, 8, 5, 5.0])) == 4


def test_interval_covers_about_ninety_percent():
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(600, 3)), columns=list("abc"))
    y = 3 * X.a.to_numpy() + rng.normal(size=600)
    m = Blend("abc").fit(X[:300], y[:300], np.arange(300))
    assert 0.84 < (np.abs(m.predict(X[300:]) - y[300:]) <= m.half_width).mean() < 0.96
