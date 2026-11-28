"""Derived features v2: every ``derived_v1`` column plus order-flow and depletion features. FROZEN.

New columns, all from the 34 raw inputs of the same tick, float64, ``EPS`` in every denominator:

- how much of the visible book recent trading would consume (``vol_*_vs_depth``, signed flow),
- whether depletion is accelerating (short-window depth change minus a longer one),
- top-of-book versus top-5 imbalance, and the size of the imbalance.
"""

from __future__ import annotations

import numpy as np

from sentinalops.models.common import derived_v1

EPS = derived_v1.EPS
NEW = ["vol_1s_vs_depth", "vol_5s_vs_depth", "signed_flow_5s_vs_depth", "depth_accel_1s_5s",
       "depth_accel_5s_30s", "l1_vs_top5_imb", "abs_depth_imbalance"]
NAMES = derived_v1.NAMES + NEW


def compute(X: np.ndarray, names: list[str]) -> np.ndarray:
    """Derived columns (n, len(NAMES)) for raw features ``X`` whose columns are ``names``."""
    X = np.asarray(X, dtype=np.float64)
    col = {n: X[:, i] for i, n in enumerate(names)}
    depth = col["depth_top5"] + EPS
    extra = np.column_stack([
        col["trade_volume_1s"] / depth,
        col["trade_volume_5s"] / depth,
        col["trade_volume_5s"] * col["trade_imbalance_5s"] / depth,
        col["depth_change_1s"] - col["depth_change_5s"],
        col["depth_change_5s"] - col["depth_change_30s"],
        col["l1_imbalance"] - col["depth_imbalance"],
        np.abs(col["depth_imbalance"]),
    ])
    return np.hstack([derived_v1.compute(X, names), extra])
