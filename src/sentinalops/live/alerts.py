"""Alert policy: budget-based severity tiers and alert episodes (chunk 35).

**Tiers.** Each tier has a *budget*: the share of ticks it may fire on (``watch`` 1%, ``warning``
0.2%, ``critical`` 0.05% by default). Its threshold is that upper quantile of the champion's own
recent scores, so the same policy works for calibrated forecasters and for detectors whose scores
aren't probabilities, and the false-alarm rate is bounded by design. The window resets when the
champion changes; until it holds ``min_scores`` scores the configured warm-up probabilities apply.

**Episodes.** Alerts are episodes, not seconds: one ``open`` when a tier is first crossed,
``escalate`` when a higher tier is crossed, ``close`` after ``close_after_ticks`` consecutive calm
ticks, then a ``cooldown_seconds`` pause before the next ``open``. Only the champion's predictions
drive episodes. The logic is a pure function of the score stream, so the evaluation replays it offline.
"""

from __future__ import annotations

import hashlib
from collections import deque
from dataclasses import asdict, dataclass, field

import numpy as np

from sentinalops.config import AlertPolicyConfig


class TierThresholds:
    def __init__(self, policy: AlertPolicyConfig, cadence_s: int = 1) -> None:
        self.policy = policy
        self.scores: deque[float] = deque(maxlen=max(1, policy.window_minutes * 60 // cadence_s))
        self.version: str | None = None
        self._since_refresh = 0
        self._current = {t.name: t.warmup_probability for t in policy.tiers}

    @property
    def warm(self) -> bool:
        return len(self.scores) >= self.policy.min_scores

    def add(self, score: float, version: str) -> None:
        if version != self.version:  # a new champion: its scores are on a different scale
            self.version, self._since_refresh = version, 0
            self.scores.clear()
            self._current = {t.name: t.warmup_probability for t in self.policy.tiers}
        self.scores.append(float(score))
        self._since_refresh += 1
        due = self._since_refresh >= self.policy.refresh_ticks or len(self.scores) == self.policy.min_scores
        if self.warm and due:
            self.refresh()

    def refresh(self) -> None:
        arr = np.fromiter(self.scores, dtype=np.float64)
        self._current = {t.name: float(np.quantile(arr, 1 - t.budget)) for t in self.policy.tiers}
        self._since_refresh = 0

    def fit(self, scores: np.ndarray) -> TierThresholds:
        """Offline: thresholds from a fixed set of scores (e.g. a training period)."""
        arr = np.asarray(scores, np.float64)
        self._current = {t.name: float(np.quantile(arr, 1 - t.budget)) for t in self.policy.tiers}
        self.scores.extend(arr[-self.scores.maxlen:])
        return self

    def thresholds(self) -> dict[str, float]:
        return dict(self._current)

    def tier(self, score: float) -> str | None:
        """The highest tier whose threshold ``score`` reaches, or None."""
        hit = None
        for t in self.policy.tiers:
            if score >= self._current[t.name]:
                hit = t.name
        return hit


@dataclass
class AlertEvent:
    alert_id: str
    kind: str  # open | escalate | close
    ts_ms: int
    tier: str
    probability: float
    threshold: float
    model_version: str
    symbol: str
    drivers: list = field(default_factory=list)
    explain_method: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def alert_id(symbol: str, start_ms: int, version: str) -> str:
    return hashlib.sha1(f"alert|{symbol}|{start_ms}|{version}".encode()).hexdigest()[:24]


class AlertManager:
    def __init__(self, policy: AlertPolicyConfig, symbol: str, cadence_s: int = 1,
                 thresholds: TierThresholds | None = None, learn: bool = True) -> None:
        self.policy, self.symbol = policy, symbol
        self.rank = {t.name: i for i, t in enumerate(policy.tiers)}
        self.thresholds = thresholds or TierThresholds(policy, cadence_s)
        self.learn = learn  # live: keep updating the score window; offline replay: fixed thresholds
        self.open: dict | None = None
        self.cooldown_until_ms = -1
        self.history: list[AlertEvent] = []

    def _event(self, kind: str, ts: int, tier: str, p: float, version: str) -> AlertEvent:
        e = AlertEvent(self.open["alert_id"], kind, ts, tier, float(p),
                       self.thresholds.thresholds()[tier], version, self.symbol)
        self.history.append(e)
        return e

    def update(self, prediction, features: dict, champion: bool = True) -> list[AlertEvent]:
        """Feed one champion prediction; returns the episode events it caused."""
        if not champion:
            return []
        p, ts, version = prediction.probability, prediction.ts_ms, prediction.model_version
        if self.learn:
            self.thresholds.add(p, version)
        tier = self.thresholds.tier(p)
        events: list[AlertEvent] = []
        if self.open is None:
            if tier is not None and ts >= self.cooldown_until_ms:
                self.open = {"alert_id": alert_id(self.symbol, ts, version), "tier": tier, "calm": 0,
                             "start": ts, "peak": p}
                events.append(self._event("open", ts, tier, p, version))
            return events
        ep = self.open
        ep["peak"] = max(ep["peak"], p)
        if tier is None:
            ep["calm"] += 1
            if ep["calm"] >= self.policy.close_after_ticks:
                events.append(self._event("close", ts, ep["tier"], ep["peak"], version))
                self.open = None
                self.cooldown_until_ms = ts + self.policy.cooldown_seconds * 1000
            return events
        ep["calm"] = 0
        if self.rank[tier] > self.rank[ep["tier"]]:
            ep["tier"] = tier
            events.append(self._event("escalate", ts, tier, p, version))
        return events

    def summary(self) -> dict:
        kinds: dict[str, int] = {}
        for e in self.history:
            kinds[e.kind] = kinds.get(e.kind, 0) + 1
        ep = self.open
        open_ = None if ep is None else {"alert_id": ep["alert_id"], "tier": ep["tier"],
                                         "since_ms": ep["start"]}
        return {"open": open_, "events": kinds, "thresholds": self.thresholds.thresholds(),
                "warm": self.thresholds.warm}
