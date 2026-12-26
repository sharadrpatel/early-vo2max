"""Download, clean and label the Malaga treadmill tests (PhysioNet, doi:10.13026/7ezk-j442)."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

BASE = "https://physionet.org/files/treadmill-exercise-cardioresp/1.0.1"
FILES = ("test_measure.csv", "subject-info.csv", "SHA256SUMS.txt")
PEAK_WINDOW_S = 30.0
MIN_PEAK_RER = 1.05  # below this the effort was probably not maximal


@dataclass
class Test:
    """One treadmill test, cut at the end of the ramp (recovery is dropped)."""
    test_id: str
    subject: int
    info: dict
    t: np.ndarray
    speed: np.ndarray
    hr: np.ndarray
    vo2: np.ndarray   # mL/min
    vco2: np.ndarray  # mL/min
    ve: np.ndarray    # L/min
    rr: np.ndarray
    vo2max: float     # mL/kg/min, highest 30 s mean
    hrmax: float
    peak_rer: float

    @property
    def hrmax_predicted(self) -> float:
        """Tanaka et al. (2001): 208 - 0.7 * age."""
        return 208.0 - 0.7 * self.info["age"]


def download(raw: Path) -> None:
    raw.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        if not (raw / name).exists():
            (raw / name).write_bytes(urlopen(f"{BASE}/{name}", timeout=600).read())
    for line in (raw / "SHA256SUMS.txt").read_text().splitlines():
        digest, name = line.split()
        path = raw / name
        if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"checksum mismatch: {name}")


def despike(x: np.ndarray, half: int = 5, n_mad: float = 5.0) -> np.ndarray:
    """Replace isolated outliers with the local median (Hampel filter) and fill gaps."""
    s = pd.Series(x, dtype=float)
    med = s.rolling(2 * half + 1, center=True, min_periods=3).median()
    mad = (s - med).abs().rolling(2 * half + 1, center=True, min_periods=3).median()
    s = s.mask((s - med).abs() > n_mad * 1.4826 * mad.clip(lower=1e-6), med)
    return s.interpolate(limit_direction="both").to_numpy()


def rolling_mean(t: np.ndarray, x: np.ndarray, window_s: float) -> np.ndarray:
    """Trailing time-weighted mean. NaN until a full window has elapsed.

    Breaths are unevenly spaced, so averaging a fixed number of rows would shorten the window
    exactly when the athlete is breathing hardest.
    """
    area = np.concatenate([[0.0], np.cumsum(np.diff(t) * (x[1:] + x[:-1]) / 2)])
    start = t - window_s
    out = (area - np.interp(start, t, area)) / window_s
    out[start < t[0]] = np.nan
    return out


def end_of_ramp(speed: np.ndarray) -> int:
    """Index of the last sample at top speed."""
    return int(np.flatnonzero(speed == speed.max())[-1])


def load(raw: Path) -> tuple[list[Test], dict]:
    measures = pd.read_csv(raw / "test_measure.csv")
    info = pd.read_csv(raw / "subject-info.csv").set_index("ID_test")
    tests, dropped = [], {"missing gas exchange": 0, "missing heart rate": 0, "submaximal effort": 0}
    for test_id, g in measures.groupby("ID_test", sort=True):
        g = g.drop_duplicates("time").iloc[: end_of_ramp(g.drop_duplicates("time").Speed.to_numpy()) + 1]
        hr_raw = g.HR.where(g.HR.between(40, 230))
        if g.VO2.isna().mean() > 0.10:
            dropped["missing gas exchange"] += 1
            continue
        if hr_raw.isna().mean() > 0.10:
            dropped["missing heart rate"] += 1
            continue
        t = g.time.to_numpy(float)
        vo2, vco2 = despike(g.VO2.to_numpy()), despike(g.VCO2.to_numpy())
        hr = despike(hr_raw.to_numpy())
        rer = np.nanmax(rolling_mean(t, vco2, PEAK_WINDOW_S) / rolling_mean(t, vo2, PEAK_WINDOW_S))
        if rer < MIN_PEAK_RER:
            dropped["submaximal effort"] += 1
            continue
        s = info.loc[test_id]
        tests.append(Test(
            test_id=test_id, subject=int(s.ID),
            info={"age": s.Age, "weight": s.Weight, "height": s.Height, "female": int(s.Sex)},
            t=t, speed=g.Speed.to_numpy(float), hr=hr, vo2=vo2, vco2=vco2,
            ve=despike(g.VE.to_numpy()), rr=despike(g.RR.to_numpy()),
            vo2max=float(np.nanmax(rolling_mean(t, vo2, PEAK_WINDOW_S)) / s.Weight),
            hrmax=float(np.nanmax(rolling_mean(t, hr, 10.0))), peak_rer=float(rer)))
    return tests, dropped
