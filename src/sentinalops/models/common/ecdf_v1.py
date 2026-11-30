"""Fixed-reference ECDF scoring for ECOD / COPOD: PyOD's formulas, O(d log n) per row. FROZEN.

PyOD scores new rows by concatenating them with its training data and recomputing every column's
empirical CDF and skewness on each call. That costs O(n) per call (about 16 ms per tick with 2,000
reference rows), and when a whole batch is scored the batch itself enters the ECDF, so batch scores
differ from one-at-a-time (live) scores.

This scorer precomputes, once per fit, each reference column sorted plus its central moments. A
row ``x`` is then scored exactly as PyOD scores that single row against the reference:

- left tail  ``F(x) = (#ref <= x + 1) / (n + 1)``,  right tail ``G(x) = (#ref >= x + 1) / (n + 1)``
  (binary search; ``+1`` and ``n + 1`` because PyOD's ECDF includes the scored row itself);
- skewness sign of reference + ``x``, updated from stored moments in O(1) per column;
- ``U_l = -log F``, ``U_r = -log G``, ``U_skew = U_l·-sign(s-1) + U_r·sign(s+1)``;
- ECOD: ``sum(max(U_skew, max(U_l, U_r)))``; COPOD: ``sum(max(U_skew, (U_l + U_r) / 2))``.

Every row is scored against the same fixed reference, so batch and live scores are identical.
"""

from __future__ import annotations

import numpy as np

METHODS = ("ecod", "copod")


class FixedECDF:
    def __init__(self, method: str) -> None:
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        self.method = method

    def fit(self, reference: np.ndarray) -> FixedECDF:
        R = np.asarray(reference, np.float64)
        self.n = len(R)
        self.sorted = np.sort(R, axis=0)
        self.mean0 = R.mean(axis=0)
        e = R - self.mean0
        self.c2, self.c3 = (e**2).sum(axis=0), (e**3).sum(axis=0)
        return self

    def _skew_sign(self, X: np.ndarray) -> np.ndarray:
        """sign(skewness) of reference + each row, per column (scipy's biased skew; 0 if no spread)."""
        n1 = self.n + 1
        d = X - self.mean0
        delta = d / n1
        m2 = (self.c2 + d**2) / n1 - delta**2
        m3 = (self.c3 + d**3) / n1 - 3 * delta * (self.c2 + d**2) / n1 + 2 * delta**3
        return np.where(m2 > 0, np.sign(m3), 0.0)

    def score(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, np.float64))
        n1 = self.n + 1
        le = np.empty_like(X)
        ge = np.empty_like(X)
        for j in range(X.shape[1]):  # one binary search per column; d is small (34)
            col = self.sorted[:, j]
            le[:, j] = np.searchsorted(col, X[:, j], side="right")
            ge[:, j] = self.n - np.searchsorted(col, X[:, j], side="left")
        u_l = -np.log((le + 1) / n1)
        u_r = -np.log((ge + 1) / n1)
        s = self._skew_sign(X)
        u_skew = u_l * -np.sign(s - 1) + u_r * np.sign(s + 1)
        other = np.maximum(u_l, u_r) if self.method == "ecod" else (u_l + u_r) / 2
        return np.maximum(u_skew, other).sum(axis=1)
