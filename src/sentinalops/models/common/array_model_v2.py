"""ArrayModelV2 and Platt calibration: the shell for the second model generation. FROZEN.

Same contract as ``array_model_v1`` (one float64 array per call, derived columns appended), with:

- ``derived_v2`` features;
- **Platt calibration**: a 1-D logistic fit ``sigmoid(a * logit(p) + b)`` on a later, embargoed
  slice. With ``a > 0`` it is strictly increasing, so it fixes probabilities (Brier score) without
  changing the ranking (AP, ROC-AUC, operating points). Isotonic steps, used by v1, collapse the top
  of the ranking when positives are few. If ``a <= 0`` the calibrator is not used;
- an **episode guard**: one stress episode yields up to 30 positive ticks, so the calibration slice
  must hold at least ``MIN_CAL_EPISODES`` separate episodes as well as ``MIN_CAL_POSITIVES`` ticks.

Diagnostics go to ``sentinal_fit_info_`` (never the model params, which the heal loop reuses).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from sentinalops.models.common import derived_v2
from sentinalops.training.splits import time_holdout

MIN_CAL_POSITIVES = 20
MIN_CAL_EPISODES = 8
_CLIP = 1e-6


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, np.float64), _CLIP, 1 - _CLIP)
    return np.log(p / (1 - p))


class PlattCalibrator:
    def __init__(self) -> None:
        self.slope = 0.0
        self.intercept = 0.0

    @property
    def usable(self) -> bool:
        return self.slope > 0

    def fit(self, p: np.ndarray, y: np.ndarray) -> PlattCalibrator:
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(_logit(p).reshape(-1, 1), np.asarray(y, int))
        self.slope, self.intercept = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        return self

    def predict(self, p: np.ndarray) -> np.ndarray:
        z = np.clip(self.slope * _logit(p) + self.intercept, -700, 700)
        return 1.0 / (1.0 + np.exp(-z))


def count_episodes(ts_ms: np.ndarray, y: np.ndarray, gap_ms: int) -> int:
    """Positive runs separated by more than ``gap_ms`` (one stress onset = one episode)."""
    t = np.sort(np.asarray(ts_ms, np.int64)[np.asarray(y) == 1])
    return 0 if len(t) == 0 else int(1 + np.sum(np.diff(t) > gap_ms))


class ArrayModelV2:
    def __init__(self, estimator: Any, feature_names: list[str], derive: bool = True,
                 calibrator: PlattCalibrator | None = None) -> None:
        self.estimator = estimator
        self.feature_names_in_ = np.array(list(feature_names), dtype=object)
        self.classes_ = np.array([0, 1])
        self.derive = derive
        self.calibrator = calibrator

    def transform(self, X) -> np.ndarray:
        names = list(self.feature_names_in_)
        A = X[names].to_numpy(dtype=np.float64) if hasattr(X, "columns") else np.asarray(X, np.float64)
        A = np.ascontiguousarray(A)
        return np.hstack([A, derived_v2.compute(A, names)]) if self.derive else A

    def predict_proba(self, X) -> np.ndarray:
        p = self.estimator.predict_proba(self.transform(X))[:, 1]
        if self.calibrator is not None:
            p = self.calibrator.predict(p)
        p = np.clip(p, 0.0, 1.0)
        return np.column_stack([1 - p, p])


def fit_with_platt(make_estimator, train, cfg, derive: bool = True) -> tuple[ArrayModelV2, dict]:
    """Fit on all but the newest 20% (after the embargo), Platt-calibrate on that slice.

    Falls back to an uncalibrated fit on all rows when there are no timestamps, too few positive
    ticks or episodes in the calibration slice, a slice with one class, or a non-positive slope.
    """
    model = ArrayModelV2(None, cfg.feature_names, derive)
    X = model.transform(train)
    y = train["label"].to_numpy().astype(int)
    info: dict = {"calibrated": False, "method": "platt", "episodes": None, "reason": None}
    if "ts_ms" not in train:
        info["reason"] = "no ts_ms: cannot hold out a later slice"
    else:
        ts = train["ts_ms"].to_numpy(np.int64)
        fit, hold = time_holdout(ts, 0.2, cfg.split_embargo_seconds)
        episodes = count_episodes(ts[hold], y[hold], cfg.label_horizon_seconds * 1000)
        info["episodes"] = episodes
        if len(np.unique(y[fit])) < 2 or len(np.unique(y[hold])) < 2:
            info["reason"] = "fit or calibration slice has one class only"
        elif y[hold].sum() < MIN_CAL_POSITIVES or episodes < MIN_CAL_EPISODES:
            info["reason"] = (f"calibration slice has {int(y[hold].sum())} positives in {episodes} episodes "
                              f"(need {MIN_CAL_POSITIVES} and {MIN_CAL_EPISODES})")
        else:
            model.estimator = make_estimator().fit(X[fit], y[fit])
            cal = PlattCalibrator().fit(model.estimator.predict_proba(X[hold])[:, 1], y[hold])
            if cal.usable:
                model.calibrator = cal
                info.update(calibrated=True, slope=cal.slope, intercept=cal.intercept,
                            reason=f"platt on the {len(hold)} newest rows")
                return model, info
            info["reason"] = f"platt slope {cal.slope:.3g} <= 0 would invert the ranking"
    model.estimator = make_estimator().fit(X, y)
    return model, info
