"""copod_v1: PyOD COPOD on the 34 features, with fast fixed-reference scoring. FROZEN.

Fitting uses PyOD's COPOD on a reference sample (at most ``REFERENCE_ROWS`` training rows) and
checks that the fast scorer (``models/common/ecdf_v1.py``) gives PyOD's own scores; the largest
difference is recorded as ``pyod_max_abs_diff`` in the fit info. Scoring then costs one binary
search per feature (well under a millisecond per tick, against about 16 ms for PyOD's per-call
recomputation), and batch scores equal live one-at-a-time scores.
"""

from __future__ import annotations

import numpy as np

from sentinalops.models.common.detector_recipe_v1 import DetectorRecipe
from sentinalops.models.common.ecdf_v1 import FixedECDF

REFERENCE_ROWS = 5000
CHECK_ROWS = 20


class PyODCOPOD:
    def __init__(self, seed: int, reference_rows: int = REFERENCE_ROWS) -> None:
        self.seed, self.reference_rows = seed, reference_rows

    def fit(self, X: np.ndarray) -> "PyODCOPOD":
        from pyod.models.copod import COPOD

        if len(X) > self.reference_rows:
            idx = np.random.default_rng(self.seed).choice(len(X), self.reference_rows, replace=False)
            X = X[np.sort(idx)]
        self.reference = X
        self.scorer = FixedECDF("copod").fit(X)
        pyod = COPOD().fit(X)  # the reference implementation, used only to verify the fast scorer
        rows = X[np.linspace(0, len(X) - 1, min(CHECK_ROWS, len(X))).astype(int)]
        theirs = np.array([pyod.decision_function(r[None, :])[0] for r in rows])
        diff = float(np.max(np.abs(self.scorer.score(rows) - theirs)))
        self.fit_info = {"reference_rows": int(len(X)), "pyod_max_abs_diff": diff}
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.scorer.score(X)


class _Recipe(DetectorRecipe):
    name = "copod_v1"

    def make(self, cfg, seed, params):
        return PyODCOPOD(seed, **params)


recipe = _Recipe()
