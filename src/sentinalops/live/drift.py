"""ADWIN drift monitoring on the live stream (chunk 29.2).

One River ``ADWIN`` per ``drift_watch`` feature (from the domain config) and one on the champion's
probability stream. ADWIN keeps an adaptive window and flags when its older and newer halves differ
significantly, i.e. the stream's level shifted.

Drift is **supporting evidence only**: the design rule is that drift alone never retrains, only a
measured drop in matured-label performance does. The live process reports drift in its health line
and saves recent events to a small JSON file; the heal service reads that file and logs it next to
each decision.

Needs the ``[anomaly]`` extra (River). Without it the monitor is off and says so once.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from sentinalops.logging import get_logger

log = get_logger("sentinalops.live.drift")
MAX_EVENTS = 200


class DriftMonitor:
    def __init__(self, cfg, delta: float = 0.002) -> None:
        self.streams = [*cfg.drift_watch, "probability"]
        self.events: list[dict] = []
        self.drifts: dict[str, int] = {}
        self.observed = 0
        try:
            from river import drift
        except ImportError:
            self.detectors = {}
            log.warning("river is not installed: drift monitoring is off (pip install -e '.[anomaly]')")
            return
        self.detectors = {s: drift.ADWIN(delta=delta) for s in self.streams}

    @property
    def enabled(self) -> bool:
        return bool(self.detectors)

    def update(self, features: dict, probability: float | None, ts_ms: int) -> list[str]:
        """Feed one tick; returns the streams that drifted at it."""
        if not self.enabled:
            return []
        self.observed += 1
        values = {s: features[s] for s in self.streams if s in features}
        if probability is not None:
            values["probability"] = probability
        hits = []
        for stream, x in values.items():
            det = self.detectors[stream]
            det.update(float(x))
            if det.drift_detected:
                hits.append(stream)
                self.drifts[stream] = self.drifts.get(stream, 0) + 1
                self.events.append({"ts_ms": int(ts_ms), "stream": stream})
        if hits:
            self.events = self.events[-MAX_EVENTS:]
            log.info("drift detected", extra={"ts_ms": ts_ms, "streams": hits})
        return hits

    def observe(self, outputs: list) -> None:
        """Feed a processor's outputs: each feature tick, with the champion's probability (the first)."""
        probs: dict[int, float] = {}
        for topic, msg in outputs:
            if topic == "predictions" and msg.ts_ms not in probs:
                probs[msg.ts_ms] = msg.probability
        for topic, msg in outputs:
            if topic == "features":
                self.update(msg.features, probs.get(msg.ts_ms), msg.ts_ms)

    def summary(self) -> dict:
        return {"enabled": self.enabled, "streams": self.streams, "observed": self.observed,
                "drifts": dict(self.drifts),
                "last_drift_ms": self.events[-1]["ts_ms"] if self.events else None}

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(self.events), encoding="utf-8")
        os.replace(tmp, path)


def read_drift(path: str | Path, since_ms: int) -> list[dict]:
    """Drift events after ``since_ms`` from the live process's file (empty if none)."""
    try:
        events = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [e for e in events if e.get("ts_ms", 0) > since_ms]
