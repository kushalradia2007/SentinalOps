"""Live quality of the champion and the persistence baseline over a rolling window (chunk 39.1-39.4).

Reads matured, non-void predictions of the champion from the ledger. The baseline
(``persistence_v1``, the "thinning book, widening spread" rank score) is scored on the same rows
from the feature snapshots stored with each prediction, so the two series cover exactly the
same ticks and the gap between them is always visible.

**Operating point.** Precision, recall and false alarms per hour are measured at a matched alert
budget: each model "alerts" on its own top ``budget`` share of the window's ticks (the watch
tier's budget, 1%). The fixed 0.5 threshold would say nothing about a calibrated model whose
probabilities rarely reach it, and a rank score like the baseline has no probability scale at
all. Matching the budget compares ranking at the alert rate the system actually runs at.

A window with no stress outcomes gives NaN for AP, precision and recall (not an error), with
the sample and positive counts alongside so a dashboard can tell "no data" from "bad model".
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from sentinalops.labels import average_precision
from sentinalops.serving.ledger import Ledger


def at_budget(y: np.ndarray, p: np.ndarray, budget: float, hours: float) -> dict:
    """Precision, recall and false alarms per hour when alerting on the top ``budget`` share of scores."""
    n = len(p)
    if n == 0:
        return {"precision": math.nan, "recall": math.nan, "false_alarms_per_hour": math.nan}
    k = max(1, int(round(budget * n)))
    order = np.argsort(-p, kind="stable")
    alert = np.zeros(n, dtype=bool)
    alert[order[:k]] = True
    hits, pos = int((alert & (y == 1)).sum()), int(y.sum())
    return {"precision": hits / k,
            "recall": hits / pos if pos else math.nan,
            "false_alarms_per_hour": (k - hits) / hours if hours > 0 else math.nan}


def scores(y: np.ndarray, p: np.ndarray, budget: float, hours: float, version: str | None) -> dict:
    return {"version": version,
            "ap": average_precision(y, p) if y.sum() else math.nan,
            "brier": float(np.mean((p - y) ** 2)) if len(y) else math.nan,
            **at_budget(y, p, budget, hours)}


def quality(ledger: Ledger, now_ms: int, window_ms: int, champion_version: str | None,
            budget: float = 0.01, baseline=None) -> dict:
    """Champion (and baseline, if given) scores on matured predictions made in the last ``window_ms``.

    ``baseline`` is a fitted model with ``predict_proba`` and ``feature_names_in_``; its Brier score
    is reported but means little, since a rank score is not a probability.
    """
    since = now_ms - window_ms
    rows = [r for r in ledger.predictions(since, now_ms, champion_version, with_features=baseline is not None)
            if r["result"] not in ("pending", "void")]
    if baseline is not None:
        rows = [r for r in rows if r["features"]]
    y = np.array([r["label"] for r in rows], dtype=float)
    p = np.array([r["probability"] for r in rows], dtype=float)
    hours = window_ms / 3_600_000
    out = {"window_minutes": window_ms / 60_000, "budget": budget, "n": len(rows), "positives": int(y.sum()),
           "base_rate": float(y.mean()) if len(y) else math.nan,
           "models": {"champion": scores(y, p, budget, hours, champion_version)}}
    if baseline is not None and rows:
        names = list(baseline.feature_names_in_)
        X = pd.DataFrame([[r["features"].get(n, np.nan) for n in names] for r in rows], columns=names)
        pb = np.asarray(baseline.predict_proba(X)[:, 1], dtype=float)
        name = getattr(baseline, "sentinal_model_name_", None)
        out["models"]["baseline"] = scores(y, pb, budget, hours, name)
    return out
