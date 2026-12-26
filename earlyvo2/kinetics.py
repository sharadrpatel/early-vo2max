"""First-order oxygen-uptake and heart-rate kinetics, with a population prior for short windows.

Oxygen uptake does not jump to the level a speed demands; it approaches it with a time constant:

    tau * dy/dt = demand(t) - y,     demand(t) = b0 + b1 * speed(t) + b2 * running(t)

`running` allows a step in cost at the walk-to-run transition. For a fixed tau the solution is linear
in b, so each fit is a 1-D search over tau wrapped around (penalised) least squares.

Two or three minutes of jogging do not pin down four parameters. `fit(..., prior=...)` therefore
returns the maximum a posteriori estimate under a Gaussian prior on (b0, b1, b2) and log(tau),
estimated from complete tests of *other* athletes. Long windows overrule the prior; short ones lean on it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

RUN_KMH = 7.0
TAU_BOUNDS = (5.0, 120.0)
MAX_KMH = 26.0  # faster than anyone in the data; caps extrapolation when heart rate is nearly flat


@dataclass
class Fit:
    tau: float
    b0: float
    b1: float
    b2: float
    rmse: float
    rho: float = 0.0  # lag-1 autocorrelation of the residuals

    def steady(self, speed: float) -> float:
        """Level the signal would settle at if this running speed were held."""
        return self.b0 + self.b1 * speed + self.b2


@dataclass
class Prior:
    mean: np.ndarray       # of (b0, b1, b2)
    precision: np.ndarray  # inverse covariance of (b0, b1, b2)
    log_tau_mean: float
    log_tau_sd: float
    noise_var: float       # residual variance, inflated for autocorrelation

    @classmethod
    def from_fits(cls, fits: list[Fit]) -> "Prior":
        b = np.array([[f.b0, f.b1, f.b2] for f in fits])
        log_tau = np.log([f.tau for f in fits])
        lo, hi = np.percentile(b, [2, 98], axis=0)  # a few failed fits must not set the spread
        keep = ((b >= lo) & (b <= hi)).all(axis=1)
        rho = float(np.clip(np.median([f.rho for f in fits]), 0.0, 0.98))
        # Consecutive breaths are correlated, so n samples carry about n*(1-rho)/(1+rho) of information.
        noise = float(np.median([f.rmse for f in fits]) ** 2 * (1 + rho) / (1 - rho))
        return cls(b[keep].mean(0), np.linalg.inv(np.cov(b[keep].T)), float(np.median(log_tau)),
                   float(1.4826 * np.median(np.abs(log_tau - np.median(log_tau))) + 0.05), noise)


def lag(t: np.ndarray, u: np.ndarray, tau: float) -> np.ndarray:
    """Exact response of tau*y' = u - y to an input held constant between samples; y(0) = u(0)."""
    y = np.empty_like(u, dtype=float)
    y[0] = u[0]
    decay = np.exp(-np.diff(t) / tau)
    for i, d in enumerate(decay):
        y[i + 1] = u[i] + (y[i] - u[i]) * d
    return y


def fit(t: np.ndarray, speed: np.ndarray, y: np.ndarray, prior: Prior | None = None) -> Fit:
    running = (speed >= RUN_KMH).astype(float)
    # With a prior the step term is always identifiable; without one it needs samples on both sides.
    use_step = prior is not None or 10 <= running.sum() <= len(t) - 10
    w = np.gradient(t).clip(0.1, 10.0)
    w = np.sqrt(w / w.mean())  # weight by time, so fast breathing does not count for more

    def solve(tau):
        X = np.column_stack([np.ones_like(t), lag(t, speed, tau)] + ([lag(t, running, tau)] if use_step else []))
        Xw, yw = X * w[:, None], y * w
        if prior is None:
            b, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
            r = yw - Xw @ b
            return b, r, float(r @ r)
        A = Xw.T @ Xw / prior.noise_var + prior.precision
        b = np.linalg.solve(A, Xw.T @ yw / prior.noise_var + prior.precision @ prior.mean)
        r, d = yw - Xw @ b, b - prior.mean
        z = (np.log(tau) - prior.log_tau_mean) / prior.log_tau_sd
        return b, r, float(r @ r / prior.noise_var + d @ prior.precision @ d + z * z)

    best = minimize_scalar(lambda log_tau: solve(np.exp(log_tau))[2], bounds=np.log(TAU_BOUNDS),
                           method="bounded", options={"xatol": 0.02})
    tau = float(np.exp(best.x))
    b, r, _ = solve(tau)
    rho = float(np.corrcoef(r[1:], r[:-1])[0, 1]) if len(r) > 10 and r.std() > 1e-9 else 0.0
    return Fit(tau, float(b[0]), float(b[1]), float(b[2]) if use_step else 0.0, float(np.sqrt(np.mean(r**2))), rho)


def speed_at(hr: Fit, hr_target: float) -> float:
    """Running speed whose steady heart rate equals `hr_target`."""
    return float(np.clip((hr_target - hr.b0 - hr.b2) / max(hr.b1, 0.5), RUN_KMH, MAX_KMH))


def extrapolate(vo2: Fit, hr: Fit, hr_target: float) -> float:
    """VO2 at that speed."""
    return vo2.steady(speed_at(hr, hr_target))
