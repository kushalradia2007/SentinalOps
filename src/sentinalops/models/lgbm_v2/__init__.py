"""lgbm_v2: shallow, regularised LightGBM, fixed tree count, Platt-calibrated. FROZEN.

Versus lgbm_v1: depth 4 / 15 leaves / 200 rows per leaf, L2 and column subsampling, and a fixed
200 trees (no nested early-stopping split: on short recordings a second held-out slice would leave
too little data for either fitting or calibration). Trains on ``OMP_NUM_THREADS`` threads when set
(all cores otherwise) and predicts single-threaded.
"""

from __future__ import annotations

import os
from typing import Any

import pandas as pd
from lightgbm import LGBMClassifier

from sentinalops.config import DomainConfig
from sentinalops.models.base import stamp
from sentinalops.models.common.array_model_v2 import ArrayModelV2, fit_with_platt

NAME = "lgbm_v2"
DEFAULTS: dict[str, Any] = {"n_estimators": 200, "learning_rate": 0.03, "max_depth": 4, "num_leaves": 15,
                            "min_child_samples": 200, "subsample": 0.8, "subsample_freq": 1,
                            "colsample_bytree": 0.7, "reg_lambda": 5.0, "verbose": -1}


def fit_threads() -> int:
    v = os.environ.get("OMP_NUM_THREADS", "").strip()
    return int(v) if v.isdigit() and int(v) > 0 else -1


class _Recipe:
    name = NAME

    def fit(self, train: pd.DataFrame, cfg: DomainConfig, seed: int = 0,
            params: dict[str, Any] | None = None) -> ArrayModelV2:
        params = dict(params or {})
        kw = {**DEFAULTS, "random_state": seed, "n_jobs": fit_threads(), **params}
        model, info = fit_with_platt(lambda: LGBMClassifier(**kw), train, cfg)
        model.estimator.set_params(n_jobs=1)
        model.sentinal_fit_info_ = info
        return stamp(model, NAME, params)


recipe = _Recipe()
