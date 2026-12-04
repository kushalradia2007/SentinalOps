"""Prometheus metrics: live pipeline, heal service, API, and the catalog every rule and panel relies on."""

import math
import urllib.request

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry, generate_latest
from prometheus_client.parser import text_string_to_metric_families

from sentinalops.config import Settings, get_domain_config
from sentinalops.data.recorder.messages import AGG_TRADE, DEPTH5
from sentinalops.heal.quality import at_budget, quality
from sentinalops.heal.registry import ModelRegistry
from sentinalops.live.__main__ import parse
from sentinalops.live.alerts import AlertManager
from sentinalops.live.drift import DriftMonitor
from sentinalops.live.heal_service import HealService
from sentinalops.live.pipeline import PipelineStats
from sentinalops.loadtest.common import free_port
from sentinalops.metrics import (
    CATALOG,
    HealCollector,
    PipelineCollector,
    PipelineMetrics,
    exported_names,
    serve,
)
from sentinalops.schemas import FeatureTick, OutcomeLabel, StressPrediction
from sentinalops.serving.app import create_app
from sentinalops.serving.ledger import Ledger
from sentinalops.serving.model import ChampionModel
from sentinalops.simulator.raw_events import make_events
from sentinalops.simulator.regimes import example_ticks, make_ticks
from sentinalops.stream.processor import StreamProcessor
from sentinalops.stream.verifier import OutcomeVerifier
from sentinalops.training.train import train

CFG = get_domain_config()
NAMES = CFG.feature_names
T0 = 1_763_200_800_000


@pytest.fixture(scope="module")
def models(tmp_path_factory):
    """Trained champion, anomaly (zscore_v1) and baseline (persistence_v1) files, as setup.sh makes them."""
    d = tmp_path_factory.mktemp("models")
    ticks = make_ticks("calm", 8_000, seed=5)
    for name, file in (("gbm_v1", "champion.joblib"), ("zscore_v1", "anomaly.joblib"),
                       ("persistence_v1", "baseline.joblib")):
        model, _, _ = train(ticks, CFG, name, {})
        joblib.dump(model, d / file)
    return d


def value(registry, name, labels=None):
    return registry.get_sample_value(name, labels or {})


def series_names(registry) -> set[str]:
    text = generate_latest(registry).decode()
    return {s.name for fam in text_string_to_metric_families(text) for s in fam.samples
            if not s.name.endswith("_created")}


def outputs(ts, features, probs, version="v001"):
    out = [("features", FeatureTick(symbol="BTCUSDT", ts_ms=ts, features=features))]
    for i, p in enumerate(probs):
        out.append(("predictions", StressPrediction(symbol="BTCUSDT", ts_ms=ts, horizon_s=30, probability=p,
                                                    alert=p >= 0.5, threshold=0.5,
                                                    model_version=version if i == 0 else "v000")))
    return out


# ---- catalog --------------------------------------------------------------------------------------
def test_catalog_names_are_prefixed_typed_and_counters_end_in_total():
    for name, (kind, help_) in CATALOG.items():
        assert name.startswith("sentinalops_") and help_
        assert kind in ("gauge", "counter", "histogram")
        assert name.endswith("_total") == (kind == "counter"), name
        assert not name.endswith(("_bucket", "_sum", "_count")), name


# ---- pipeline: per-tick observations ------------------------------------------------------------------
def test_observe_sets_market_gauges_probability_anomaly_and_delay(models):
    calm, _ = example_ticks()
    reg = CollectorRegistry()
    m = PipelineMetrics(reg, 0.5, anomaly=ChampionModel(models / "anomaly.joblib", NAMES),
                        now_ms=lambda: T0 + 700)
    m.observe(outputs(T0, calm, [0.04, 0.2]))
    assert value(reg, "sentinalops_market_rel_spread") == pytest.approx(calm["rel_spread"])
    assert value(reg, "sentinalops_market_depth_top5") == pytest.approx(calm["depth_top5"])
    assert value(reg, "sentinalops_market_trades_per_second") == pytest.approx(calm["trade_intensity_1s"])
    assert value(reg, "sentinalops_stress_probability_last", {"role": "champion"}) == 0.04
    assert value(reg, "sentinalops_stress_probability_last", {"role": "shadow"}) == 0.2
    assert value(reg, "sentinalops_stress_probability_count", {"role": "champion"}) == 1
    assert 0 < value(reg, "sentinalops_anomaly_score_last") < 1
    assert value(reg, "sentinalops_anomaly_score_count") == 1
    assert value(reg, "sentinalops_tick_publish_delay_seconds_sum") == pytest.approx(0.7)
    assert value(reg, "sentinalops_alert_threshold") == 0.5
    assert value(reg, "sentinalops_model_info", {"role": "champion", "version": "v001"}) == 1
    assert m.errors == 0


def test_stressed_ticks_score_higher_on_the_anomaly_detector(models):
    calm, stressed = example_ticks()
    reg = CollectorRegistry()
    m = PipelineMetrics(reg, 0.5, anomaly=ChampionModel(models / "anomaly.joblib", NAMES))
    m.observe(outputs(T0, calm, []))
    calm_score = value(reg, "sentinalops_anomaly_score_last")
    m.observe(outputs(T0 + 1000, stressed, []))
    assert value(reg, "sentinalops_anomaly_score_last") > calm_score


def test_model_info_moves_to_the_new_version_without_a_stale_series():
    calm, _ = example_ticks()
    reg = CollectorRegistry()
    m = PipelineMetrics(reg, 0.5)
    m.observe(outputs(T0, calm, [0.1], version="v001"))
    m.observe(outputs(T0 + 1000, calm, [0.1], version="v002"))
    assert value(reg, "sentinalops_model_info", {"role": "champion", "version": "v002"}) == 1
    assert value(reg, "sentinalops_model_info", {"role": "champion", "version": "v001"}) is None


def test_observe_never_raises():
    m = PipelineMetrics(CollectorRegistry(), 0.5)
    m.observe([("features", object())])  # no .features: counted, not raised
    assert m.errors == 1


def test_no_anomaly_model_means_no_anomaly_samples(tmp_path):
    calm, _ = example_ticks()
    reg = CollectorRegistry()
    m = PipelineMetrics(reg, 0.5, anomaly=ChampionModel(tmp_path / "missing.joblib", NAMES))
    m.observe(outputs(T0, calm, [0.1]))
    assert value(reg, "sentinalops_anomaly_score_count") == 0 and m.errors == 0


# ---- pipeline: scrape-time collector -------------------------------------------------------------------
def fed_processor(seconds=120):
    """A processor (no model) fed a warm synthetic feed, plus the time of its newest event."""
    depth, trades = make_events(T0, seconds, snapshot_ms=100, trades_per_s=5, seed=1)
    proc = StreamProcessor(CFG)
    rows = sorted([(AGG_TRADE, r) for r in trades.to_dict("records")] +
                  [(DEPTH5, r) for r in depth.to_dict("records")], key=lambda kr: kr[1]["recv_time_ms"])
    for kind, row in rows:
        proc.on_event(kind, row)
    return proc, rows[-1][1]["recv_time_ms"]


def test_feed_is_healthy_while_fresh_and_unhealthy_once_stale():
    proc, last = fed_processor()
    assert proc.stats.last_tick_valid  # warmed up: the last tick had features
    clock = {"now": last + 1000}
    reg = CollectorRegistry()
    reg.register(PipelineCollector(proc, None, PipelineStats(), None, None, CFG.stale_ms,
                                   now_ms=lambda: clock["now"]))
    assert value(reg, "sentinalops_feed_healthy") == 1
    assert value(reg, "sentinalops_feed_last_event_age_seconds") == pytest.approx(1.0)
    assert value(reg, "sentinalops_feed_lag_seconds") is not None
    assert value(reg, "sentinalops_events_total", {"stream": DEPTH5}) > 0
    assert value(reg, "sentinalops_late_events_total", {"stream": AGG_TRADE}) == 0
    assert value(reg, "sentinalops_ticks_total", {"state": "features"}) > 0
    clock["now"] = last + CFG.stale_ms + 1000  # the feed went quiet
    assert value(reg, "sentinalops_feed_healthy") == 0


def test_suspended_tick_makes_the_feed_unhealthy_even_with_fresh_events():
    proc, last = fed_processor()
    proc.advance(last + 30_000)  # ticks with no fresh book: suspended
    assert not proc.stats.last_tick_valid
    reg = CollectorRegistry()
    reg.register(PipelineCollector(proc, None, PipelineStats(), None, None, CFG.stale_ms,
                                   now_ms=lambda: last))
    assert value(reg, "sentinalops_feed_healthy") == 0


def test_alert_severity_and_tier_thresholds():
    stats = PipelineStats(alert_manager=AlertManager(CFG.alert_policy, CFG.symbol))
    reg = CollectorRegistry()
    reg.register(PipelineCollector(None, None, stats, None, None, CFG.stale_ms))
    assert value(reg, "sentinalops_alert_severity") == 0
    assert value(reg, "sentinalops_alert_tier_threshold", {"tier": "watch"}) == pytest.approx(0.30)
    stats.alert_manager.open = {"tier": "warning"}
    assert value(reg, "sentinalops_alert_severity") == 2


# ---- heal: quality and collector ------------------------------------------------------------------------
def test_at_budget_on_a_perfect_and_a_useless_ranking():
    y = np.array([1] * 5 + [0] * 495, dtype=float)
    perfect = at_budget(y, y.copy(), 0.01, hours=1)
    assert perfect == {"precision": 1.0, "recall": 1.0, "false_alarms_per_hour": 0.0}
    useless = at_budget(y, -y, 0.01, hours=1)  # ranks every stress tick last
    assert useless["precision"] == 0.0 and useless["recall"] == 0.0 and useless["false_alarms_per_hour"] == 5


def fill_ledger(led: Ledger, n=600, stress_every=40, version="v001"):
    calm, stressed = example_ticks()
    for i in range(n):
        y = 1 if i % stress_every == 0 else 0
        feats = stressed if y else calm
        p = 0.6 if y else 0.05
        pred = StressPrediction(symbol="BTCUSDT", ts_ms=T0 + i * 1000, horizon_s=30, probability=p,
                                alert=p >= 0.5, threshold=0.5, model_version=version)
        led.add_prediction(pred, feats)
        led.add_outcome(OutcomeLabel(symbol="BTCUSDT", ts_ms=T0 + i * 1000, horizon_s=30, label=y))


def test_quality_scores_champion_and_baseline_on_the_same_rows(tmp_path, models):
    led = Ledger(tmp_path / "l.sqlite")
    fill_ledger(led)
    baseline = joblib.load(models / "baseline.joblib")
    q = quality(led, T0 + 600_000, 600_000, "v001", 0.01, baseline)
    assert q["n"] == 600 and q["positives"] == 15
    champ, base = q["models"]["champion"], q["models"]["baseline"]
    assert champ["version"] == "v001" and base["version"] == "persistence_v1"
    assert champ["ap"] == pytest.approx(1.0) and champ["precision"] == 1.0  # perfectly separated
    assert 0 <= base["ap"] <= 1 and not math.isnan(base["brier"])


def test_quality_with_no_stress_reports_nan_not_an_error(tmp_path):
    led = Ledger(tmp_path / "l.sqlite")
    fill_ledger(led, n=100, stress_every=10_000)  # only i=0 is stress
    q = quality(led, T0 + 600_000, 590_000, "v001")  # window starts after the one stress tick
    assert q["positives"] == 0 and q["n"] > 0
    assert math.isnan(q["models"]["champion"]["ap"]) and math.isnan(q["models"]["champion"]["recall"])
    assert "baseline" not in q["models"]


def test_heal_collector_after_a_cycle(tmp_path, models):
    reg = ModelRegistry(tmp_path / "models")
    joblib.dump(joblib.load(models / "champion.joblib"), reg.champion_path)
    joblib.dump(joblib.load(models / "baseline.joblib"), reg.root / "baseline.joblib")
    led = Ledger(tmp_path / "l.sqlite")
    svc = HealService(CFG, led, reg, baseline_path=reg.root / "baseline.joblib")
    svc.tick(T0)  # bootstraps v001; the window is empty
    metrics = CollectorRegistry()
    metrics.register(HealCollector(svc))
    assert value(metrics, "sentinalops_model_promotions_total") == 1
    assert value(metrics, "sentinalops_model_info", {"role": "champion", "version": "v001"}) == 1
    assert value(metrics, "sentinalops_live_samples") == 0
    assert math.isnan(value(metrics, "sentinalops_live_ap", {"model": "champion", "version": "v001"}))
    assert value(metrics, "sentinalops_heal_last_cycle_timestamp_seconds") == T0 / 1000
    assert svc.health()["quality"]["n"] == 0  # strict JSON in the health line too

    fill_ledger(led, version="v001")
    svc.tick(T0 + 600_000)
    assert value(metrics, "sentinalops_live_samples") > 0
    baseline_ap = value(metrics, "sentinalops_live_ap", {"model": "baseline", "version": "persistence_v1"})
    assert baseline_ap is not None


# ---- every exported series is catalogued ----------------------------------------------------------------
def test_every_exported_series_is_in_the_catalog(tmp_path, models):
    calm, _ = example_ticks()
    proc, last = fed_processor()
    stats = PipelineStats(drift=DriftMonitor(CFG), alert_manager=AlertManager(CFG.alert_policy, CFG.symbol))
    reg = CollectorRegistry()
    stats.metrics = PipelineMetrics(reg, 0.5, anomaly=ChampionModel(models / "anomaly.joblib", NAMES))
    stats.metrics.observe(outputs(T0, calm, [0.1, 0.2]))
    reg.register(PipelineCollector(proc, OutcomeVerifier(CFG), stats, None, None, CFG.stale_ms))

    hreg = ModelRegistry(tmp_path / "models")
    joblib.dump(joblib.load(models / "champion.joblib"), hreg.champion_path)
    svc = HealService(CFG, Ledger(tmp_path / "l.sqlite"), hreg)
    svc.tick(T0)
    svc.last_drift_report = {"status": "ok", "drift_share": 0.1, "generated_ms": T0}
    heal = CollectorRegistry()
    heal.register(HealCollector(svc))

    exported = series_names(reg) | series_names(heal)
    unknown = exported - exported_names()
    assert not unknown, f"not in metrics.CATALOG: {sorted(unknown)}"


# ---- API and serving ------------------------------------------------------------------------------------
def test_api_counts_requests_by_route_template(tmp_path, models):
    settings = Settings(model_path=models / "champion.joblib", data_dir=tmp_path / "data")
    with TestClient(create_app(settings)) as c:
        c.get("/health")
        c.get("/features/BTCUSDT")  # 503 (feature store off) is still a request
        c.get("/metrics/")
        text = c.get("/metrics/").text
    fams = {f.name: f for f in text_string_to_metric_families(text)}
    samples = {(s.labels["route"], s.labels["status"]): s.value
               for s in fams["sentinalops_http_requests"].samples if s.name.endswith("_total")}
    assert samples[("/health", "200")] == 1
    assert samples[("/features/{symbol}", "503")] == 1
    assert not any(route.startswith("/metrics") for route, _ in samples)
    assert "sentinalops_http_request_duration_seconds" in fams


def test_serve_exposes_the_registry_on_localhost():
    reg = CollectorRegistry()
    PipelineMetrics(reg, 0.42)
    port = free_port()
    serve(reg, port)
    body = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5).read().decode()
    assert "sentinalops_alert_threshold 0.42" in body


def test_cli_takes_a_metrics_port():
    assert parse(["--metrics-port", "9110"]).metrics_port == 9110
    assert parse([]).metrics_port == 0


def test_anomaly_model_is_labelled_by_its_model_name(models):
    calm, _ = example_ticks()
    reg = CollectorRegistry()
    m = PipelineMetrics(reg, 0.5, anomaly=ChampionModel(models / "anomaly.joblib", NAMES))
    m.observe(outputs(T0, calm, []))
    assert value(reg, "sentinalops_model_info", {"role": "anomaly", "version": "zscore_v1"}) == 1
