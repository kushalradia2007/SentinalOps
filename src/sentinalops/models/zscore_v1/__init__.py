"""zscore_v1: mean absolute z-score of key liquidity features vs training statistics. FROZEN.

The simple statistical baseline (chunk 27.2): how many standard deviations the book and the trading
are from normal, averaged over spread, depth, imbalance, depth change, intensity and volatility.
"""

from __future__ import annotations

import numpy as np

from sentinalops.models.common.detector_recipe_v1 import DetectorRecipe

COLUMNS = ["rel_spread", "depth_top5", "depth_imbalance", "depth_change_30s", "trade_intensity_5s",
           "realized_vol_30s"]


class ZScore:
    def fit(self, X: np.ndarray) -> ZScore:
        self.mean, self.std = X.mean(axis=0), X.std(axis=0)
        self.std[self.std == 0] = 1.0
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return np.abs((X - self.mean) / self.std).mean(axis=1)


class _Recipe(DetectorRecipe):
    name, columns = "zscore_v1", COLUMNS

    def make(self, cfg, seed, params):
        return ZScore()


recipe = _Recipe()
