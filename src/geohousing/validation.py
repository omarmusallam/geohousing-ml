"""Random vs spatial cross-validation.

Random K-fold lets near-identical neighbouring locations land in both train and
test, which can make a model look better than it will be on a NEW area.
Spatial (grouped) K-fold keeps whole grid squares out of training.
"""
from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold


def scores(y_true, y_pred) -> dict:
    return {"rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "r2": float(r2_score(y_true, y_pred))}


def cross_validate(model, X, y, scheme: str, groups=None, n_splits: int = 5, seed: int = 42) -> dict:
    if scheme == "random":
        splitter = KFold(n_splits, shuffle=True, random_state=seed).split(X)
    elif scheme == "spatial":
        if groups is None:
            raise ValueError("spatial CV needs groups")
        splitter = GroupKFold(n_splits).split(X, y, groups)
    else:
        raise ValueError(scheme)
    folds = []
    for tr, te in splitter:
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        folds.append(scores(y.iloc[te], m.predict(X.iloc[te])))
    return {k: {"mean": float(np.mean([f[k] for f in folds])), "std": float(np.std([f[k] for f in folds]))}
            for k in folds[0]}
