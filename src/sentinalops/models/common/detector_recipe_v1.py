"""Shared recipe plumbing for detector packages v1. FROZEN."""

from __future__ import annotations

from typing import Any

from sentinalops.models.base import stamp
from sentinalops.models.common.detector_v1 import fit_detector


class DetectorRecipe:
    """Subclasses set ``name`` and implement ``make(cfg, seed, params)`` -> a fresh detector."""

    name = ""
    columns: list[str] | None = None
    calm_only = False

    def make(self, cfg, seed: int, params: dict) -> Any:  # pragma: no cover - abstract
        raise NotImplementedError

    def fit(self, train, cfg, seed: int = 0, params: dict | None = None):
        params = dict(params or {})
        model, info = fit_detector(self.make(cfg, seed, params), train, cfg, self.columns, self.calm_only)
        model.sentinal_fit_info_ = {**info, **getattr(model.detector, "fit_info", {})}
        return stamp(model, self.name, params)
