"""Reproduce every number in the README:  python run.py   (about 7 minutes on two cores)"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold

from earlyvo2.data import download, load
from earlyvo2.features import DEMOGRAPHIC, GAS, WATCH, feature_table, fit_pair, learn_priors
from earlyvo2.model import Blend

ROOT = Path(__file__).parent
CUTOFFS = [0.70, 0.75, 0.80, 0.85, 0.90]
SEEDS = [0, 1, 2]
FEATURES = {"demographics": DEMOGRAPHIC, "watch": DEMOGRAPHIC + WATCH, "full": DEMOGRAPHIC + WATCH + GAS}
TARGETS = ("vo2max", "peak_speed")
# One-number physiological estimates, each recalibrated on the training folds so they compete fairly with ML.
EXTRAPOLATIONS = {"vo2max": {"textbook": "vo2_textbook", "kinetic": "vo2_kinetic"},
                  "peak_speed": {"kinetic": "speed_at_hrmax"}}


def cross_validate(tests) -> pd.DataFrame:
    """Out-of-fold predictions in long form: one row per test, cutoff, repeat, target and model."""
    full = [fit_pair(t, len(t.t) - 1) for t in tests]
    subject = np.array([t.subject for t in tests])
    out = []
    for seed in SEEDS:
        for tr, te in GroupKFold(5, shuffle=True, random_state=seed).split(subject, groups=subject):
            priors = learn_priors([full[i] for i in tr])  # training athletes only
            for c in CUTOFFS:
                A, B = (feature_table([tests[i] for i in part], c, priors) for part in (tr, te))
                for target in TARGETS:
                    y = A[target].to_numpy()
                    preds = {}
                    for name, col in EXTRAPOLATIONS[target].items():
                        lo, hi = A[col].quantile([0.01, 0.99])
                        lr = LinearRegression().fit(A[[col]].clip(lo, hi), y)
                        preds[name] = lr.predict(B[[col]].clip(lo, hi)), np.nan
                    if target == "vo2max":
                        preds["textbook_raw"] = B.vo2_textbook.to_numpy(), np.nan
                    for name, cols in FEATURES.items():
                        m = Blend(cols, seed=seed).fit(A, y, A.subject.to_numpy())
                        preds[name] = m.predict(B), m.half_width
                    for name, (pred, hw) in preds.items():
                        out.append(pd.DataFrame({
                            "test_id": B.index, "subject": B.subject.to_numpy(), "seed": seed, "cutoff": c,
                            "target": target, "model": name, "y": B[target].to_numpy(), "pred": pred, "half_width": hw,
                            "time_frac": (B.cut_time / B.test_time).to_numpy(),
                            "vo2_frac": (B.vo2_at_cut / B.vo2max).to_numpy()}))
        print("finished repeat", seed, flush=True)
    return pd.concat(out, ignore_index=True)


def bootstrap_ci(values, subject, n=2000, seed=0):
    """95% CI of a mean, resampling athletes rather than tests."""
    g = pd.Series(np.asarray(values)).groupby(np.asarray(subject)).agg(["sum", "count"]).to_numpy()
    pick = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    return [round(float(q), 2) for q in np.percentile(g[pick, 0].sum(1) / g[pick, 1].sum(1), [2.5, 97.5])]


def score(oof: pd.DataFrame) -> dict:
    res = {}
    for (target, c), d in oof.groupby(["target", "cutoff"]):
        entry = {"tests": int(d.test_id.nunique()), "athletes": int(d.subject.nunique()),
                 "median_pct_of_test_time": round(float(d.time_frac.median() * 100), 1),
                 "median_pct_of_vo2max_reached": round(float(d.vo2_frac.median() * 100), 1), "models": {}}
        for name, e in d.groupby("model"):
            err = e.pred - e.y
            m = {"mae": round(float(err.abs().mean()), 2), "mae_ci": bootstrap_ci(err.abs(), e.subject),
                 "rmse": round(float(np.sqrt((err**2).mean())), 2), "bias": round(float(err.mean()), 2),
                 "r2": round(float(1 - (err**2).sum() / ((e.y - e.y.mean()) ** 2).sum()), 3)}
            if e.half_width.notna().all():
                m["coverage_90"] = round(float((err.abs() <= e.half_width).mean()), 3)
                m["half_width"] = round(float(e.half_width.mean()), 2)
            entry["models"][name] = m
        res.setdefault(target, {})[f"{c:.2f}"] = entry
    return res


def paired_gain(oof, target, cutoff, a, b) -> dict:
    """How much lower the MAE of model `a` is than that of `b`, on the same tests."""
    d = oof[(oof.target == target) & (oof.cutoff == cutoff)].assign(abs_err=lambda x: (x.pred - x.y).abs())
    w = d.pivot_table(index=["seed", "test_id", "subject"], columns="model", values="abs_err").reset_index()
    diff = w[b] - w[a]
    return {"gain": round(float(diff.mean()), 2), "ci": bootstrap_ci(diff, w.subject)}


def repeat_tests(tests) -> dict:
    """What do repeat tests of one athlete within a year say about the labels?

    If VO2max moved because fitness moved, peak speed should move with it. If the gas analyser's
    calibration moved, VO2 at an easy fixed speed should shift by the same proportion as VO2max.
    """
    def vo2_at(t, kmh):
        m = (t.speed >= kmh - 1) & (t.speed <= kmh + 1)
        return t.vo2[m].mean() / t.info["weight"] if m.sum() > 10 else np.nan

    d = pd.DataFrame([{"s": t.subject, "age": t.info["age"], "vo2max": t.vo2max, "peak_speed": t.speed.max(),
                       "easy": vo2_at(t, 10.0)} for t in tests]).sort_values(["s", "age"])
    pairs = []
    for _, g in d.groupby("s"):
        for (_, a), (_, b) in zip(g.iloc[:-1].iterrows(), g.iloc[1:].iterrows()):
            if b.age - a.age <= 1.0:
                pairs.append({k: np.log(b[k] / a[k]) for k in ("vo2max", "peak_speed", "easy")})
    p = pd.DataFrame(pairs).dropna()
    mad = lambda x: 1.4826 * (x - x.median()).abs().median()
    typical = {k: round(float(mad(p[k]) / np.sqrt(2) * 100), 1) for k in p}  # robust to the same outlier
    return {"pairs_within_one_year": len(p), "typical_error_pct": typical,
            # Rank correlations: one athlete's reading rose 80%, which would dominate a Pearson r.
            "rank_corr_vo2max_vs_easy_vo2": round(float(p.vo2max.corr(p.easy, method="spearman")), 2),
            "rank_corr_vo2max_vs_peak_speed": round(float(p.vo2max.corr(p.peak_speed, method="spearman")), 2)}


if __name__ == "__main__":
    download(ROOT / "data" / "raw")
    tests, dropped = load(ROOT / "data" / "raw")
    print(len(tests), "tests kept; dropped:", dropped)
    print(repeat_tests(tests), flush=True)
    (ROOT / "results").mkdir(exist_ok=True)
    oof = cross_validate(tests)
    oof.to_csv(ROOT / "data" / "oof.csv", index=False)
    # Fitter athletes reach a given cutoff later, so cutoffs are compared on tests usable at all of them.
    common = oof[oof.groupby(["seed", "test_id"]).cutoff.transform("nunique") == len(CUTOFFS)]
    metrics = {
        "tests": len(tests), "athletes": len({t.subject for t in tests}), "dropped": dropped,
        "vo2max_mean_sd": [round(float(f([t.vo2max for t in tests])), 1) for f in (np.mean, np.std)],
        "peak_speed_mean_sd": [round(float(f([t.speed.max() for t in tests])), 1) for f in (np.mean, np.std)],
        "repeat_tests": repeat_tests(tests), "all_usable": score(oof), "same_tests": score(common),
        "gains_at_0.85": {
            "vo2max: full vs textbook": paired_gain(oof, "vo2max", 0.85, "full", "textbook"),
            "vo2max: kinetic vs textbook": paired_gain(oof, "vo2max", 0.85, "kinetic", "textbook"),
            "vo2max: watch vs demographics": paired_gain(oof, "vo2max", 0.85, "watch", "demographics"),
            "peak_speed: watch vs demographics": paired_gain(oof, "peak_speed", 0.85, "watch", "demographics"),
            "peak_speed: full vs watch": paired_gain(oof, "peak_speed", 0.85, "full", "watch")}}
    (ROOT / "results" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    for target in TARGETS:
        for c, e in metrics["all_usable"][target].items():
            print(target, c, e["tests"], f"{e['median_pct_of_test_time']}% of test",
                  {n: (m["mae"], m.get("coverage_90")) for n, m in e["models"].items()})
    print(json.dumps(metrics["gains_at_0.85"], indent=1))
