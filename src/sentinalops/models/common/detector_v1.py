"""Detector shell v1: unsupervised anomaly detectors behind the model contract. FROZEN.

A ``Detector`` has ``fit(X) -> self`` and ``score(X) -> ndarray`` (higher = more anomalous). The
``DetectorModel`` shell gives it the contract every model package has (``predict_proba``,
``feature_names_in_``, ``classes_``), so detectors are evaluated, tracked and served like forecasters.

Scores become (0, 1) through ``ScoreMap``: ``0.5 + 0.5 * z / (1 + |z|)`` of the robust z-score
against the *training* scores. Unlike a logistic it never saturates to exactly 1.0 in floating point,
so it stays strictly increasing even for extreme anomalies: ranking (AP, ROC-AUC) is the detector's own.
Labels are never used, except that a detector may ask to see only calm rows (``calm_only``).
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np


class Detector(Protocol):
    def fit(self, X: np.ndarray) -> Detector: ...

    def score(self, X: np.ndarray) -> np.ndarray: ...


class ScoreMap:
    def __init__(self) -> None:
        self.center, self.scale = 0.0, 1.0

    def fit(self, scores: np.ndarray) -> ScoreMap:
        s = np.asarray(scores, np.float64)
        s = s[np.isfinite(s)]
        self.center = float(np.median(s)) if len(s) else 0.0
        q75, q25 = (np.percentile(s, [75, 25]) if len(s) else (1.0, 0.0))
        iqr = (q75 - q25) / 1.349
        self.scale = float(iqr) if iqr > 0 else (float(np.std(s)) if len(s) and np.std(s) > 0 else 1.0)
        return self

    def __call__(self, scores: np.ndarray) -> np.ndarray:
        z = (np.nan_to_num(np.asarray(scores, np.float64), nan=self.center) - self.center) / self.scale
        return 0.5 + 0.5 * z / (1.0 + np.abs(z))


class DetectorModel:
    def __init__(self, detector: Any, feature_names: list[str], columns: list[str] | None = None) -> None:
        self.detector = detector
        self.feature_names_in_ = np.array(list(feature_names), dtype=object)
        self.columns = list(columns or feature_names)
        self.classes_ = np.array([0, 1])
        self.score_map = ScoreMap()

    def transform(self, X) -> np.ndarray:
        if hasattr(X, "columns"):
            return np.ascontiguousarray(X[self.columns].to_numpy(dtype=np.float64))
        A = np.asarray(X, np.float64)
        idx = [list(self.feature_names_in_).index(c) for c in self.columns]
        return np.ascontiguousarray(A[:, idx])

    def predict_proba(self, X) -> np.ndarray:
        p = self.score_map(self.detector.score(self.transform(X)))
        return np.column_stack([1 - p, p])


def fit_detector(detector: Any, train, cfg, columns: list[str] | None = None,
                 calm_only: bool = False) -> tuple[DetectorModel, dict]:
    """Fit ``detector`` on the training rows (only label-0 rows if ``calm_only``), then its score map."""
    model = DetectorModel(detector, cfg.feature_names, columns)
    rows = train[train["label"] == 0] if calm_only and "label" in train else train
    X = model.transform(rows)
    model.detector = detector.fit(X)
    model.score_map.fit(model.detector.score(X))
    return model, {"unsupervised": True, "calm_only": calm_only, "trained_rows": int(len(X)),
                   "columns": len(model.columns)}
