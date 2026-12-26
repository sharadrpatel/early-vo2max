"""Draw the README figures from results/metrics.json and the cached predictions (run after run.py)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from earlyvo2.data import load
from earlyvo2.features import fit_pair, learn_priors, window
from earlyvo2.kinetics import RUN_KMH, lag

ROOT = Path(__file__).parent
OUT = ROOT / "results/figures"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
plt.rcParams.update({
    "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "savefig.dpi": 200, "figure.constrained_layout.use": True})


def curves(res):
    """Error against how early the test is stopped, on the same tests at every cutoff."""
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    panels = [("vo2max", "Error in VO2max (mL/kg/min)", [("demographics", MUTED, "Age, sex, body size"),
               ("textbook", ORANGE, "Textbook extrapolation"), ("full", BLUE, "Full model")]),
              ("peak_speed", "Error in peak speed (km/h)", [("demographics", MUTED, "Age, sex, body size"),
               ("watch", AQUA, "Heart rate + speed only"), ("full", BLUE, "Full model")])]
    for ax, (target, ylabel, lines) in zip(axes, panels):
        d = res["same_tests"][target]
        x = [100 * float(c) for c in d]
        for name, colour, label in lines:
            m = [e["models"][name] for e in d.values()]
            ax.fill_between(x, *zip(*[k["mae_ci"] for k in m]), color=colour, alpha=0.12, lw=0)
            ax.plot(x, [k["mae"] for k in m], "-o", color=colour, lw=2, ms=7, mec="white", mew=1.2, label=label)
        ax.set(xlabel="Stopped at this % of age-predicted max heart rate", ylabel=ylabel, ylim=(0, None), xticks=x)
        ax.legend(frameon=False, loc="lower left", labelcolor=INK)
    axes[0].set_title("Predicting VO2max")
    axes[1].set_title("Predicting peak treadmill speed")
    fig.savefig(OUT / "error_by_cutoff.png")


def drift(tests, res):
    """Repeat tests within a year: does VO2max move with peak speed, or with the cost of easy running?"""
    rows = []
    for t in tests:
        m = np.abs(t.speed - 10) <= 1
        if m.sum() > 10:
            rows.append((t.subject, t.info["age"], t.vo2max, t.speed.max(), t.vo2[m].mean() / t.info["weight"]))
    d = pd.DataFrame(rows, columns=["s", "age", "vo2max", "speed", "easy"]).sort_values(["s", "age"])
    n = d.groupby("s").shift(-1)
    ok = (n.age - d.age) <= 1
    pct = {k: 100 * (n[k] / d[k] - 1)[ok] for k in ("vo2max", "speed", "easy")}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), sharey=True)
    r = res["repeat_tests"]
    for ax, k, title, xl, corr in (
            (axes[0], "speed", "Barely follows peak speed", "Change in peak speed (%)", r["rank_corr_vo2max_vs_peak_speed"]),
            (axes[1], "easy", "Follows the reading at an easy jog", "Change in VO2 at 10 km/h (%)", r["rank_corr_vo2max_vs_easy_vo2"])):
        ax.axhline(0, color=GRID, lw=1.2)
        ax.axvline(0, color=GRID, lw=1.2)
        ax.plot(pct[k], pct["vo2max"], "o", ms=7, color=BLUE, mec="white", mew=1, alpha=0.85)
        ax.set(xlabel=xl)
        ax.set_title(f"{title} ({corr:.2f})")
    axes[0].set_ylabel("Change in measured VO2max (%)")
    fig.savefig(OUT / "repeat_tests.png")


def example(tests, oof):
    """One athlete near the median error: what the model sees, and what it has to guess."""
    d = oof[(oof.target == "vo2max") & (oof.model == "full") & (oof.cutoff == 0.80) & (oof.seed == 0)].copy()
    d["err"] = (d.pred - d.y).abs()
    d = d[d.time_frac.between(0.5, 0.6)]
    pick = d.iloc[(d.err - d.err.median()).abs().argmin()]
    test = next(t for t in tests if t.test_id == pick.test_id)
    priors = learn_priors([fit_pair(t, len(t.t) - 1) for t in tests if t.subject != test.subject][:300])
    i = window(test, 0.80)
    f_hr, f_vo2 = fit_pair(test, i, priors)
    t, kg = test.t / 60, test.info["weight"]
    m = test.speed > 0
    model = np.full(len(t), np.nan)
    run = (test.speed[m] >= RUN_KMH).astype(float)
    model[m] = f_vo2.b0 + f_vo2.b1 * lag(test.t[m], test.speed[m], f_vo2.tau) + f_vo2.b2 * lag(test.t[m], run, f_vo2.tau)
    fig, ax = plt.subplots(figsize=(8.4, 4.2))
    ax.axvspan(t[0], t[i], color=BLUE, alpha=0.07, lw=0)
    ax.plot(t[: i + 1], test.vo2[: i + 1] / kg, ".", ms=4, color=BLUE, label="Breaths the model sees")
    ax.plot(t[i + 1:], test.vo2[i + 1:] / kg, ".", ms=4, color="#b5b5b5", label="Breaths it never sees")
    ax.plot(t, model, color=ORANGE, lw=2, label="Kinetics fitted to the shaded part only")
    ax.errorbar(t[-1] + 0.5, pick.pred, yerr=pick.half_width, fmt="D", ms=8, color=INK, capsize=4, label="Predicted VO2max, 90% interval")
    ax.axhline(test.vo2max, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.annotate(f"measured {test.vo2max:.1f}", (t[0], test.vo2max), xytext=(2, 5), textcoords="offset points", color=MUTED)
    ax.annotate(f"{pick.pred:.1f}", (t[-1] + 0.5, pick.pred), xytext=(9, 0), textcoords="offset points", va="center")
    ax.set(xlabel="Minutes", ylabel="VO2 (mL/kg/min)", xlim=(t[0], t[-1] + 1.6), ylim=(0, None))
    ax.legend(frameon=False, loc="lower right", labelcolor=INK, fontsize=10)
    ax.set_title("Stopping at 80% of predicted max heart rate")
    fig.savefig(OUT / "example.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    res = json.loads((ROOT / "results/metrics.json").read_text())
    tests, _ = load(ROOT / "data/raw")
    oof = pd.read_csv(ROOT / "data/oof.csv")
    curves(res)
    drift(tests, res)
    example(tests, oof)
