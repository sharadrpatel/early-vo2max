"""Turn the start of a test into features. Nothing after the cutoff is ever read."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .data import Test, rolling_mean
from .kinetics import RUN_KMH, Fit, Prior, extrapolate, fit, speed_at

DEMOGRAPHIC = ["age", "weight", "height", "bmi", "female"]
WATCH = ["hr_start", "hr_slope", "hr_step", "hr_tau", "hr_rmse", "speed_at_cut", "minutes_running",
         "speed_at_hrmax", "hr_at_8", "speed_per_beat"]
GAS = ["vo2_at_cut", "vo2_slope", "vo2_tau", "o2_pulse", "rer_at_cut", "rer_rise", "ve_vo2_at_cut",
       "rr_at_cut", "tidal_volume", "vo2_kinetic"]
MIN_WINDOW_S = 60.0
MIN_RUNNING_S = 30.0


def cutoff_index(test: Test, fraction: float) -> int | None:
    """First sample where 15 s mean HR reaches `fraction` of age-predicted maximum.

    The rule uses age and past heart rate only, so a tester could apply it live. Using the athlete's
    measured maximum instead would leak the outcome into the window length.
    """
    hits = np.flatnonzero(rolling_mean(test.t, test.hr, 15.0) >= fraction * test.hrmax_predicted)
    return int(hits[0]) if hits.size else None


def window(test: Test, fraction: float) -> int | None:
    """Cutoff index, or None when the window holds too little running to say anything about it."""
    i = cutoff_index(test, fraction)
    if i is None or test.t[i] - test.t[0] < MIN_WINDOW_S:
        return None
    running = test.speed[: i + 1] >= RUN_KMH
    if not running.any() or test.t[i] - test.t[np.argmax(running)] < MIN_RUNNING_S:
        return None
    return i


def fit_pair(test: Test, i: int, priors: tuple[Prior, Prior] | None = None) -> tuple[Fit, Fit]:
    """(heart rate, VO2 per kg) kinetics on samples 0..i, ignoring any standing start."""
    t, speed = test.t[: i + 1], test.speed[: i + 1]
    m = speed > 0
    p_hr, p_vo2 = priors or (None, None)
    return (fit(t[m], speed[m], test.hr[: i + 1][m], p_hr),
            fit(t[m], speed[m], test.vo2[: i + 1][m] / test.info["weight"], p_vo2))


def learn_priors(full_fits: list[tuple[Fit, Fit]]) -> tuple[Prior, Prior]:
    return Prior.from_fits([f[0] for f in full_fits]), Prior.from_fits([f[1] for f in full_fits])


def textbook_extrapolation(test: Test, i: int) -> float:
    """Classical submaximal estimate: straight line of VO2 on HR, read off at 208 - 0.7*age."""
    hr, vo2 = test.hr[: i + 1], test.vo2[: i + 1] / test.info["weight"]
    slope, intercept = np.polyfit(hr, vo2, 1)
    return float(intercept + slope * test.hrmax_predicted)


def early_features(test: Test, i: int, priors: tuple[Prior, Prior]) -> dict:
    s = slice(0, i + 1)
    t, speed, hr = test.t[s], test.speed[s], test.hr[s]
    vo2, vco2, ve, rr = test.vo2[s], test.vco2[s], test.ve[s], test.rr[s]
    f_hr, f_vo2 = fit_pair(test, i, priors)
    kg, hr_top = test.info["weight"], test.hrmax_predicted

    def last(x):
        return float(rolling_mean(t, x, 30.0)[-1])

    third = max(len(t) // 3, 5)
    v, h = last(vo2), last(hr)
    rer = last(vco2) / v
    return {
        **test.info, "bmi": kg / (test.info["height"] / 100) ** 2,
        "hr_start": float(np.median(hr[t <= t[0] + 60])), "hr_slope": f_hr.b1, "hr_step": f_hr.b2,
        "hr_tau": f_hr.tau, "hr_rmse": f_hr.rmse, "speed_at_cut": float(speed[-1]),
        "minutes_running": float((t[-1] - t[np.argmax(speed >= RUN_KMH)]) / 60),
        "speed_at_hrmax": speed_at(f_hr, hr_top), "hr_at_8": f_hr.steady(8.0),
        "speed_per_beat": float(speed[-1]) / h,
        "vo2_at_cut": v / kg, "vo2_slope": f_vo2.b1, "vo2_tau": f_vo2.tau, "o2_pulse": v / h / kg,
        "rer_at_cut": rer, "rer_rise": rer - float(np.median(vco2[:third] / vo2[:third].clip(100))),
        "ve_vo2_at_cut": last(ve) * 1000 / v, "rr_at_cut": last(rr),
        "tidal_volume": last(ve) / last(rr) / kg * 1000,
        "vo2_kinetic": extrapolate(f_vo2, f_hr, hr_top),
        "vo2_textbook": textbook_extrapolation(test, i),
        "cut_time": float(t[-1]), "test_time": float(test.t[-1]),
    }


def feature_table(tests: list[Test], fraction: float, priors: tuple[Prior, Prior]) -> pd.DataFrame:
    rows = {}
    for test in tests:
        i = window(test, fraction)
        if i is not None:
            rows[test.test_id] = {**early_features(test, i, priors), "subject": test.subject, "vo2max": test.vo2max,
                                  "peak_speed": float(test.speed.max())}
    return pd.DataFrame.from_dict(rows, orient="index")
