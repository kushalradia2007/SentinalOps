"""Prometheus metrics for the live pipeline and the heal service (chunks 37 and 39.3).

Naming guide: ``docs/metrics.md``. Every metric this project exports is listed in ``CATALOG``;
the alert rules and the Grafana dashboard may only use names from it (tested), so a rename
cannot silently empty a panel or disarm a rule.

Two kinds of metric:

- **Read at scrape time** (``PipelineCollector``, ``HealCollector``): counters and gauges that the
  processes already keep for their health lines. Nothing extra runs on the hot path, and the
  numbers always agree with the health line.
- **Observed per tick** (``PipelineMetrics.observe``): the market gauges, the stress-probability
  and anomaly-score histograms, and the tick-to-publish delay.

Each process serves its own registry on 127.0.0.1 (``serve``): the pipeline on 9110 and the heal
service on 9111 by default (``--metrics-port``). The API keeps ``/metrics`` on its own port.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable

from prometheus_client import CollectorRegistry, Gauge, Histogram, start_http_server
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily

from sentinalops.logging import get_logger

log = get_logger("sentinalops.metrics")
P = "sentinalops_"

# name -> (type, help). Counters are listed with their ``_total`` name, histograms by base name.
CATALOG: dict[str, tuple[str, str]] = {
    # ---- market (37.2), one value per feature tick
    f"{P}market_rel_spread": ("gauge", "Relative bid-ask spread of the latest tick"),
    f"{P}market_bid_depth": ("gauge", "Top-5 bid depth (base asset) of the latest tick"),
    f"{P}market_ask_depth": ("gauge", "Top-5 ask depth (base asset) of the latest tick"),
    f"{P}market_depth_top5": ("gauge", "Top-5 depth, both sides, of the latest tick"),
    f"{P}market_depth_imbalance": ("gauge", "Top-5 depth imbalance (bid - ask) / (bid + ask)"),
    f"{P}market_trades_per_second": ("gauge", "Trades in the last second"),
    f"{P}market_realized_vol_30s": ("gauge", "Realized volatility over 30 s"),
    # ---- forecast and anomaly (37.3)
    f"{P}stress_probability": ("histogram", "Stress probability per scored tick, by role"),
    f"{P}stress_probability_last": ("gauge", "Latest stress probability, by role"),
    f"{P}anomaly_score": ("histogram", "Anomaly score (zscore_v1, 0-1) per tick"),
    f"{P}anomaly_score_last": ("gauge", "Latest anomaly score (zscore_v1, 0-1)"),
    f"{P}tick_publish_delay_seconds": ("histogram", "Tick time to prediction published (includes lateness)"),
    f"{P}alert_threshold": ("gauge", "Fixed alert threshold on the stress probability"),
    f"{P}alert_tier_threshold": ("gauge", "Current probability threshold of each alert tier"),
    f"{P}alert_severity": ("gauge", "Open alert episode's tier: 0 none, 1 watch, 2 warning, 3 critical"),
    f"{P}alert_events_total": ("counter", "Alert episode events, by kind"),
    f"{P}model_info": ("gauge", "1 for the model version serving each role"),
    # ---- pipeline health
    f"{P}events_total": ("counter", "Raw events processed, by stream"),
    f"{P}late_events_total": ("counter", "Events that arrived after their tick (must stay 0)"),
    f"{P}ticks_total": ("counter", "Ticks due, by state (features or suspended)"),
    f"{P}predictions_total": ("counter", "Predictions made, by role"),
    f"{P}scoring_errors_total": ("counter", "Ticks the champion could not score"),
    f"{P}worker_errors_total": ("counter", "Rows a pipeline worker failed on"),
    f"{P}bus_drops_total": ("counter", "Messages dropped by a full bus queue"),
    f"{P}ledger_writes_total": ("counter", "Ledger rows written, by kind"),
    f"{P}ledger_errors_total": ("counter", "Failed ledger writes"),
    f"{P}outcomes_total": ("counter", "Outcomes verified, by result (stress, calm, void)"),
    f"{P}feature_store_writes_total": ("counter", "Online feature-store rows written"),
    f"{P}feature_store_errors_total": ("counter", "Failed online feature-store writes"),
    f"{P}feed_healthy": ("gauge", "1 when the feed is fresh and the last tick had features, else 0"),
    f"{P}feed_last_event_age_seconds": ("gauge", "Seconds since the newest raw event"),
    f"{P}feed_lag_seconds": ("gauge", "Receive time minus exchange time of the latest trade"),
    f"{P}feed_reconnects_total": ("counter", "WebSocket reconnects"),
    f"{P}feed_gaps_total": ("counter", "Feed gaps logged"),
    f"{P}drift_detections_total": ("counter", "ADWIN drift detections on the live stream, by stream"),
    # ---- heal service and live quality (39.3)
    f"{P}live_ap": ("gauge", "Average precision of matured predictions in the window, by model"),
    f"{P}live_brier": ("gauge", "Brier score of matured predictions in the window, by model"),
    f"{P}live_precision": ("gauge", "Precision at the alert threshold in the window, by model"),
    f"{P}live_recall": ("gauge", "Recall at the alert threshold in the window, by model"),
    f"{P}live_false_alarms_per_hour": ("gauge", "Alerts on calm outcomes per hour in the window, by model"),
    f"{P}live_base_rate": ("gauge", "Share of matured predictions that were stress, in the window"),
    f"{P}live_samples": ("gauge", "Matured, non-void predictions in the window"),
    f"{P}live_positives": ("gauge", "Stress outcomes among them"),
    f"{P}model_degraded": ("gauge", "1 when live AP is below the champion's reference by the margin"),
    f"{P}matured_labels": ("gauge", "Matured labels since the champion was promoted"),
    f"{P}champion_reference_ap": ("gauge", "The champion's holdout AP (the degradation reference)"),
    f"{P}model_promotions_total": ("counter", "Champion promotions (bootstrap, manual and healed)"),
    f"{P}model_rollbacks_total": ("counter", "Champion rollbacks"),
    f"{P}heal_attempts_total": ("counter", "Retrains the heal loop started"),
    f"{P}heal_rejections_total": ("counter", "Challengers the gates rejected"),
    f"{P}heal_last_cycle_timestamp_seconds": ("gauge", "When the heal loop last finished a cycle"),
    f"{P}drift_share": ("gauge", "Share of features drifted in the last Evidently report"),
    f"{P}drift_report_timestamp_seconds": ("gauge", "When the last Evidently report was generated"),
    # ---- API (37.1)
    f"{P}http_requests_total": ("counter", "API requests, by method, route and status"),
    f"{P}http_request_duration_seconds": ("histogram", "API request latency, by method and route"),
}

MARKET = {  # feature -> metric
    "rel_spread": f"{P}market_rel_spread",
    "bid_depth": f"{P}market_bid_depth",
    "ask_depth": f"{P}market_ask_depth",
    "depth_top5": f"{P}market_depth_top5",
    "depth_imbalance": f"{P}market_depth_imbalance",
    "trade_intensity_1s": f"{P}market_trades_per_second",
    "realized_vol_30s": f"{P}market_realized_vol_30s",
}
PROBABILITY_BUCKETS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)
SCORE_BUCKETS = tuple(i / 10 for i in range(1, 11))
DELAY_BUCKETS = (0.25, 0.5, 0.6, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0)
SEVERITY = {"watch": 1, "warning": 2, "critical": 3}


def exported_names() -> set[str]:
    """Every series name Prometheus will see (histograms expand to _bucket/_sum/_count)."""
    out = set()
    for name, (kind, _) in CATALOG.items():
        out |= {f"{name}_bucket", f"{name}_sum", f"{name}_count"} if kind == "histogram" else {name}
    return out


def _help(name: str) -> str:
    return CATALOG[name][1]


def _counter(name: str, labels: Iterable[str] = ()) -> CounterMetricFamily:
    # CounterMetricFamily takes the name without _total and adds it.
    return CounterMetricFamily(name.removesuffix("_total"), _help(name), labels=list(labels))


def _gauge(name: str, labels: Iterable[str] = ()) -> GaugeMetricFamily:
    return GaugeMetricFamily(name, _help(name), labels=list(labels))


def _finite(x) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return math.nan
    return x if math.isfinite(x) else math.nan


class PipelineMetrics:
    """Per-tick observations for the live pipeline. ``observe`` never raises."""

    def __init__(self, registry: CollectorRegistry, alert_threshold: float, anomaly=None,
                 now_ms: Callable[[], int] | None = None) -> None:
        self.anomaly = anomaly  # a ChampionModel over anomaly.joblib, or None
        self.now_ms = now_ms or (lambda: int(time.time() * 1000))
        self.market = {f: Gauge(m, _help(m), registry=registry) for f, m in MARKET.items()}
        self.prob = Histogram(f"{P}stress_probability", _help(f"{P}stress_probability"), ["role"],
                              buckets=PROBABILITY_BUCKETS, registry=registry)
        self.prob_last = Gauge(f"{P}stress_probability_last", _help(f"{P}stress_probability_last"), ["role"],
                               registry=registry)
        self.score = Histogram(f"{P}anomaly_score", _help(f"{P}anomaly_score"), buckets=SCORE_BUCKETS,
                               registry=registry)
        self.score_last = Gauge(f"{P}anomaly_score_last", _help(f"{P}anomaly_score_last"), registry=registry)
        self.delay = Histogram(f"{P}tick_publish_delay_seconds", _help(f"{P}tick_publish_delay_seconds"),
                               buckets=DELAY_BUCKETS, registry=registry)
        self.info = Gauge(f"{P}model_info", _help(f"{P}model_info"), ["role", "version"], registry=registry)
        Gauge(f"{P}alert_threshold", _help(f"{P}alert_threshold"), registry=registry).set(alert_threshold)
        self._versions: dict[str, str] = {}
        self.errors = 0

    def observe(self, outputs: list) -> None:
        try:
            self._observe(outputs)
        except Exception as e:  # noqa: BLE001 - metrics must never stop scoring
            self.errors += 1
            if self.errors in (1, 10, 100) or self.errors % 1000 == 0:
                log.warning("metrics observe failed", extra={"errors": self.errors, "error": repr(e)[:200]})

    def _observe(self, outputs: list) -> None:
        now = self.now_ms()
        seen: set[int] = set()
        for topic, msg in outputs:
            if topic == "features":
                for f, g in self.market.items():
                    if f in msg.features:
                        g.set(_finite(msg.features[f]))
                if self.anomaly is not None and self.anomaly.available:
                    s, _ = self.anomaly.predict(msg.features)
                    self.score.observe(s)
                    self.score_last.set(s)
                    model, version = self.anomaly.current()  # cached: no reload unless the file changed
                    self._version("anomaly", getattr(model, "sentinal_model_name_", None) or version)
            elif topic == "predictions":
                role = "shadow" if msg.ts_ms in seen else "champion"  # champion first, as published
                seen.add(msg.ts_ms)
                self.prob.labels(role).observe(msg.probability)
                self.prob_last.labels(role).set(msg.probability)
                self._version(role, msg.model_version)
                if role == "champion":
                    self.delay.observe(max(now - msg.ts_ms, 0) / 1000)

    def _version(self, role: str, version: str) -> None:
        if self._versions.get(role) != version:
            old = self._versions.get(role)
            if old is not None:
                self.info.remove(role, old)
            self.info.labels(role, version).set(1)
            self._versions[role] = version


class PipelineCollector:
    """Reads the pipeline's existing counters at scrape time (the same numbers as the health line)."""

    def __init__(self, processor, verifier, stats, bus, feed, stale_ms: int,
                 now_ms: Callable[[], int] | None = None) -> None:
        self.processor, self.verifier, self.stats, self.bus, self.feed = processor, verifier, stats, bus, feed
        self.stale_ms = stale_ms
        self.now_ms = now_ms or (lambda: int(time.time() * 1000))

    def collect(self):
        s = self.stats
        published = _counter(f"{P}ledger_writes_total", ["kind"])
        published.add_metric(["prediction"], s.ledger_predictions)
        published.add_metric(["outcome"], s.ledger_outcomes)
        yield published
        for name, value in ((f"{P}ledger_errors_total", s.ledger_errors),
                            (f"{P}worker_errors_total", s.worker_errors),
                            (f"{P}feature_store_writes_total", s.feast_writes),
                            (f"{P}feature_store_errors_total", s.feast_errors)):
            c = _counter(name)
            c.add_metric([], value)
            yield c
        drops = _counter(f"{P}bus_drops_total", ["topic"])
        for topic, n in dict(getattr(self.bus, "drops", {}) or {}).items():
            drops.add_metric([topic], n)
        yield drops
        yield from self._processor()
        if self.verifier is not None:
            out = _counter(f"{P}outcomes_total", ["result"])
            for result, n in dict(self.verifier.stats.outcomes).items():
                out.add_metric([str(result)], n)
            yield out
        if self.feed is not None:
            r = self.feed.recorder.stats
            for name, value in ((f"{P}feed_reconnects_total", r.reconnects),
                                (f"{P}feed_gaps_total", r.gaps_written)):
                c = _counter(name)
                c.add_metric([], value)
                yield c
        yield from self._alerts()
        if getattr(s, "drift", None) is not None:
            d = _counter(f"{P}drift_detections_total", ["stream"])
            for stream in s.drift.streams:
                d.add_metric([stream], s.drift.drifts.get(stream, 0))
            yield d

    def _processor(self):
        p = self.processor
        if p is None:
            return
        st = p.stats
        ev, late = _counter(f"{P}events_total", ["stream"]), _counter(f"{P}late_events_total", ["stream"])
        for kind in st.events:
            ev.add_metric([kind], st.events[kind])
            late.add_metric([kind], st.late.get(kind, 0))
        yield ev
        yield late
        ticks = _counter(f"{P}ticks_total", ["state"])
        ticks.add_metric(["features"], st.feature_ticks)
        ticks.add_metric(["suspended"], st.suspended_ticks)
        yield ticks
        preds = _counter(f"{P}predictions_total", ["role"])
        preds.add_metric(["champion"], st.predictions)
        preds.add_metric(["shadow"], st.shadow_predictions)
        yield preds
        err = _counter(f"{P}scoring_errors_total")
        err.add_metric([], st.scoring_errors)
        yield err
        now = self.now_ms()
        last = max(st.last_event_ms.values(), default=None)
        age = _gauge(f"{P}feed_last_event_age_seconds")
        age.add_metric([], math.nan if last is None else max(now - last, 0) / 1000)
        yield age
        healthy = _gauge(f"{P}feed_healthy")
        fresh = last is not None and now - last <= self.stale_ms
        healthy.add_metric([], 1.0 if fresh and st.last_tick_valid else 0.0)
        yield healthy
        lag = _gauge(f"{P}feed_lag_seconds")
        lag.add_metric([], math.nan if st.last_trade_lag_ms is None else st.last_trade_lag_ms / 1000)
        yield lag

    def _alerts(self):
        m = getattr(self.stats, "alert_manager", None)
        if m is None:
            return
        sev = _gauge(f"{P}alert_severity")
        sev.add_metric([], float(SEVERITY.get(m.open["tier"], 0)) if m.open else 0.0)
        yield sev
        thr = _gauge(f"{P}alert_tier_threshold", ["tier"])
        for tier, value in m.thresholds.thresholds().items():
            thr.add_metric([tier], _finite(value))
        yield thr
        kinds: dict[str, int] = {}
        for e in m.history:
            kinds[e.kind] = kinds.get(e.kind, 0) + 1
        c = _counter(f"{P}alert_events_total", ["kind"])
        for kind in ("open", "escalate", "close"):
            c.add_metric([kind], kinds.get(kind, 0))
        yield c


class HealCollector:
    """Reads the heal service's last cycle, its quality snapshot and the registry at scrape time."""

    def __init__(self, service) -> None:
        self.service = service

    def collect(self):
        svc = self.service
        q = getattr(svc, "quality", None) or {}
        families = {k: _gauge(f"{P}live_{k}", ["model", "version"])
                    for k in ("ap", "brier", "precision", "recall", "false_alarms_per_hour")}
        base = _gauge(f"{P}live_base_rate")
        samples, positives = _gauge(f"{P}live_samples"), _gauge(f"{P}live_positives")
        for model, row in q.get("models", {}).items():
            for k, fam in families.items():
                fam.add_metric([model, str(row.get("version"))], _finite(row.get(k)))
        if q:
            base.add_metric([], _finite(q.get("base_rate")))
            samples.add_metric([], float(q.get("n", 0)))
            positives.add_metric([], float(q.get("positives", 0)))
        yield from families.values()
        yield base
        yield samples
        yield positives

        r = svc.last
        d = r.decision if r else None
        deg = _gauge(f"{P}model_degraded")
        if d is not None and d.degradation is not None:
            deg.add_metric([], 1.0 if d.degradation.degraded else 0.0)
            ref = _gauge(f"{P}champion_reference_ap")
            ref.add_metric([], _finite(d.degradation.reference_ap))
            yield ref
        yield deg
        if d is not None and d.matured is not None:
            m = _gauge(f"{P}matured_labels")
            m.add_metric([], float(d.matured))
            yield m

        reg = svc.registry
        for name, kind in ((f"{P}model_promotions_total", "promote"),
                           (f"{P}model_rollbacks_total", "rollback"),
                           (f"{P}heal_attempts_total", "heal_attempt"),
                           (f"{P}heal_rejections_total", "rejected")):
            c = _counter(name)
            c.add_metric([], reg.count(kind))
            yield c
        state = reg.state()
        info = _gauge(f"{P}model_info", ["role", "version"])
        if state.champion:
            info.add_metric(["champion", state.champion], 1.0)
        if state.shadow:
            info.add_metric(["shadow", state.shadow], 1.0)
        yield info
        if svc.last_now_ms is not None:
            t = _gauge(f"{P}heal_last_cycle_timestamp_seconds")
            t.add_metric([], svc.last_now_ms / 1000)
            yield t
        dr = svc.last_drift_report
        if dr and dr.get("status") == "ok":
            share = _gauge(f"{P}drift_share")
            share.add_metric([], _finite(dr.get("drift_share")))
            yield share
            ts = _gauge(f"{P}drift_report_timestamp_seconds")
            ts.add_metric([], dr["generated_ms"] / 1000)
            yield ts


def serve(registry: CollectorRegistry, port: int, addr: str = "127.0.0.1") -> None:
    """Expose ``registry`` on http://addr:port/metrics in a background thread (port 0 = off)."""
    if port:
        start_http_server(port, addr=addr, registry=registry)
        log.info("metrics endpoint", extra={"addr": addr, "port": port})
