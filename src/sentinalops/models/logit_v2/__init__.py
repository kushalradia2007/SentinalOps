"""logit_v2: standardised logistic regression on 34 + derived_v2 features, Platt-calibrated. FROZEN.

Versus logit_v1: no class weighting, so even the uncalibrated fallback predicts near the base rate
(class weighting inflates probabilities, which hurts Brier and the heal loop's calibration gate).
"""

from __future__ import annotations

from typing import Any

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from sentinalops.config import DomainConfig
from sentinalops.models.base import stamp
from sentinalops.models.common.array_model_v2 import ArrayModelV2, fit_with_platt

NAME = "logit_v2"
DEFAULTS: dict[str, Any] = {"C": 0.5, "max_iter": 1000}


class _Recipe:
    name = NAME

    def fit(self, train: pd.DataFrame, cfg: DomainConfig, seed: int = 0,
            params: dict[str, Any] | None = None) -> ArrayModelV2:
        params = dict(params or {})
        kw = {**DEFAULTS, **params}
        model, info = fit_with_platt(
            lambda: make_pipeline(StandardScaler(), LogisticRegression(random_state=seed, **kw)), train, cfg)
        model.sentinal_fit_info_ = info
        return stamp(model, NAME, params)


recipe = _Recipe()
