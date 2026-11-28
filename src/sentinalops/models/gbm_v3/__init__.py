"""gbm_v3: shallow, heavily regularised gradient boosting, Platt-calibrated. FROZEN.

Versus gbm_v2: no internal early stopping (its random 15% split leaks 1 Hz overlapping labels),
small trees with large leaves (a few dozen stress episodes cannot support deep trees), derived_v2.
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from sentinalops.config import DomainConfig
from sentinalops.models.base import stamp
from sentinalops.models.common.array_model_v2 import ArrayModelV2, fit_with_platt

NAME = "gbm_v3"
DEFAULTS: dict[str, Any] = {"max_iter": 200, "learning_rate": 0.04, "max_depth": 4, "max_leaf_nodes": 15,
                            "min_samples_leaf": 200, "l2_regularization": 5.0, "early_stopping": False}


class _Recipe:
    name = NAME

    def fit(self, train: pd.DataFrame, cfg: DomainConfig, seed: int = 0,
            params: dict[str, Any] | None = None) -> ArrayModelV2:
        params = dict(params or {})
        kw = {**DEFAULTS, "random_state": seed, **params}
        model, info = fit_with_platt(lambda: HistGradientBoostingClassifier(**kw), train, cfg)
        model.sentinal_fit_info_ = info
        return stamp(model, NAME, params)


recipe = _Recipe()
