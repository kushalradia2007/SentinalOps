"""hst_v1: River Half-Space Trees, an online anomaly detector that learns one tick at a time. FROZEN.

Features are min-max scaled with the training ranges (clipped to [0, 1], as Half-Space Trees expect).
It learns on at most the newest ``MAX_LEARN_ROWS`` training ticks, one at a time, the way it would
learn on the live stream; the score is ``score_one`` (higher = more anomalous).
"""

from __future__ import annotations

import numpy as np

from sentinalops.models.common.detector_recipe_v1 import DetectorRecipe

COLUMNS = ["rel_spread", "depth_top5", "depth_imbalance", "depth_change_5s", "depth_change_30s",
           "trade_intensity_5s", "realized_vol_30s", "trade_imbalance_5s"]
MAX_LEARN_ROWS = 20_000
DEFAULTS = {"n_trees": 25, "height": 8, "window_size": 250}


class HST:
    def __init__(self, seed: int, **kw) -> None:
        self.seed, self.kw = seed, {**DEFAULTS, **kw}

    def _scale(self, X: np.ndarray) -> np.ndarray:
        return np.clip((X - self.lo) / self.span, 0.0, 1.0)

    def fit(self, X: np.ndarray) -> HST:
        from river import anomaly

        X = X[-MAX_LEARN_ROWS:]
        self.lo, hi = np.percentile(X, 0.5, axis=0), np.percentile(X, 99.5, axis=0)
        self.span = np.where(hi > self.lo, hi - self.lo, 1.0)
        self.model = anomaly.HalfSpaceTrees(seed=self.seed, **self.kw)
        for row in self._scale(X):
            self.model.learn_one(dict(enumerate(row.tolist())))
        self.fit_info = {"learned_rows": int(len(X))}
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.array([self.model.score_one(dict(enumerate(r.tolist()))) for r in self._scale(X)])


class _Recipe(DetectorRecipe):
    name, columns = "hst_v1", COLUMNS

    def make(self, cfg, seed, params):
        return HST(seed, **params)


recipe = _Recipe()
