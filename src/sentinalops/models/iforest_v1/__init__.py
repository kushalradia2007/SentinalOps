"""iforest_v1: scikit-learn IsolationForest on the 34 features. FROZEN.

64 trees: scikit-learn scores a row tree by tree in Python, so the tree count sets single-tick
latency (200 trees measured 44 ms p99; 64 keeps it well under 10 ms).
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest

from sentinalops.models.common.detector_recipe_v1 import DetectorRecipe

DEFAULTS = {"n_estimators": 64, "max_samples": 4096}


class IForest:
    def __init__(self, seed: int, **kw) -> None:
        self.model = IsolationForest(random_state=seed, n_jobs=1, **{**DEFAULTS, **kw})

    def fit(self, X: np.ndarray) -> IForest:
        self.model.fit(X)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return -self.model.score_samples(X)  # higher = more anomalous


class _Recipe(DetectorRecipe):
    name = "iforest_v1"

    def make(self, cfg, seed, params):
        return IForest(seed, **params)


recipe = _Recipe()
