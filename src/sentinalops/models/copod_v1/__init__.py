"""copod_v1: PyOD COPOD on the 34 features. FROZEN.

PyOD scores new rows against its training data on every call, so the reference is a fixed sample of
at most ``REFERENCE_ROWS`` training rows: single-tick scoring stays fast.
"""

from __future__ import annotations

import numpy as np

from sentinalops.models.common.detector_recipe_v1 import DetectorRecipe

REFERENCE_ROWS = 2000


class PyODCOPOD:
    def __init__(self, seed: int, reference_rows: int = REFERENCE_ROWS) -> None:
        self.seed, self.reference_rows = seed, reference_rows

    def fit(self, X: np.ndarray) -> PyODCOPOD:
        from pyod.models.copod import COPOD

        if len(X) > self.reference_rows:
            idx = np.random.default_rng(self.seed).choice(len(X), self.reference_rows, replace=False)
            X = X[np.sort(idx)]
        self.model = COPOD().fit(X)
        self.fit_info = {"reference_rows": int(len(X))}
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.model.decision_function(X)


class _Recipe(DetectorRecipe):
    name = "copod_v1"

    def make(self, cfg, seed, params):
        return PyODCOPOD(seed, **params)


recipe = _Recipe()
