"""Ridge + gradient boosting blend with conformal intervals. Every split keeps an athlete on one side."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 25)))


def boosted(seed=0):
    return LGBMRegressor(objective="l1", n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=20,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0,
                         random_state=seed, n_jobs=1, verbose=-1)


class Blend:
    """Blend weight and interval width both come from inner out-of-fold predictions on the training set."""

    def __init__(self, columns, coverage=0.90, seed=0):
        self.columns, self.coverage, self.seed = list(columns), coverage, seed

    def fit(self, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> "Blend":
        X = X[self.columns]
        oof = np.zeros((len(y), 2))
        for tr, te in GroupKFold(5, shuffle=True, random_state=self.seed).split(X, y, groups):
            oof[te, 0] = ridge().fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
            oof[te, 1] = boosted(self.seed).fit(X.iloc[tr], y[tr]).predict(X.iloc[te])
        grid = np.linspace(0, 1, 11)
        self.w = float(grid[np.argmin([np.abs(y - oof @ [1 - w, w]).mean() for w in grid])])
        err = np.sort(np.abs(y - oof @ [1 - self.w, self.w]))
        self.half_width = float(err[min(int(np.ceil((len(err) + 1) * self.coverage)) - 1, len(err) - 1)])
        self.models = [ridge().fit(X, y), boosted(self.seed).fit(X, y)]
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X = X[self.columns]
        return (1 - self.w) * self.models[0].predict(X) + self.w * self.models[1].predict(X)
