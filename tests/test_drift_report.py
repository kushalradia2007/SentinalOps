"""Evidently drift reports over the prediction ledger: evidence for humans, never a retrain trigger."""

import json
import math
from contextlib import contextmanager

import numpy as np
import pandas as pd
import pytest

from sentinalops.config import get_domain_config
from sentinalops.monitoring import drift_report as D
from sentinalops.schemas import StressPrediction
from sentinalops.serving.ledger import Ledger

CFG = get_domain_config()
NAMES = CFG.feature_names
T0 = 1_763_200_800_000
HOUR = 3_600_000


def frame(n, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    data = {name: rng.normal(1.0, 1.0, n) for name in NAMES}
    for name in NAMES[:20]:  # a regime change moves most of the book
        data[name] = data[name] + shift
    return pd.DataFrame(data)


def fill_ledger(ledger, start_ms, n, shift=0.0, seed=0, version="v1"):
    preds = []
    for i, row in enumerate(frame(n, shift, seed).to_dict("records")):
        p = StressPrediction(symbol="BTCUSDT", ts_ms=start_ms + i * 1000, horizon_s=30, probability=0.1,
                             alert=False, threshold=0.5, model_version=version,
                             prediction_id=f"{version}-{start_ms + i * 1000}")
        preds.append((p, row))
    ledger.add_many(preds, [])


evidently = pytest.mark.skipif(not D.available(), reason="evidently not installed (pip install -e .[drift])")


@evidently
def test_a_planted_shift_is_flagged():
    report = D.compare(frame(4000, seed=1), frame(1500, shift=2.0, seed=2), CFG.drift_threshold)
    assert report["status"] == "ok" and report["drifted"] is True
    assert report["drift_share"] >= 0.5
    assert set(NAMES[:20]) <= set(report["drifted_columns"])
    col = report["columns"][NAMES[0]]
    assert {"method", "threshold", "value", "drifted"} <= set(col) and col["drifted"] is True


@evidently
def test_a_stable_stream_is_not_flagged():
    report = D.compare(frame(4000, seed=3), frame(1500, seed=4), CFG.drift_threshold)
    assert report["status"] == "ok" and report["drifted"] is False
    assert report["drift_share"] < CFG.drift_threshold


@evidently
def test_too_little_data_is_reported_not_raised():
    report = D.compare(frame(50), frame(1500), CFG.drift_threshold, min_rows=200)
    assert report["status"] == "insufficient_data" and report["drifted"] is None
    assert report["reference_rows"] == 50


def test_missing_evidently_degrades_to_unavailable(monkeypatch):
    monkeypatch.setattr(D, "available", lambda: False)
    report = D.compare(frame(4000), frame(1500), CFG.drift_threshold)
    assert report["status"] == "unavailable" and report["drifted"] is None


@evidently
def test_constant_and_missing_columns_keep_strict_json():
    ref, cur = frame(3000, seed=5), frame(1000, seed=6)
    ref["rel_spread"], cur["rel_spread"] = 0.0, 0.0  # constant: some distances divide by zero
    cur.loc[:10, "bid_depth"] = np.nan
    report = D.compare(ref, cur, CFG.drift_threshold)
    assert report["status"] == "ok"
    json.dumps(report, allow_nan=False)


def test_telemetry_is_switched_off(monkeypatch):
    monkeypatch.delenv("ITERATIVE_DO_NOT_TRACK", raising=False)
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    D.disable_telemetry()
    import os

    assert os.environ["ITERATIVE_DO_NOT_TRACK"] and os.environ["DO_NOT_TRACK"] == "1"


def test_ledger_frame_keeps_one_row_per_tick(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    fill_ledger(ledger, T0, 300, version="v1")
    fill_ledger(ledger, T0, 300, version="v2")  # a shadow scored the same ticks
    df = D.ledger_frame(ledger, T0, T0 + HOUR, NAMES)
    assert len(df) == 300 and list(df.columns) == NAMES


def test_windows_use_the_champion_training_window_when_known():
    meta = {"window": [T0, T0 + 6 * HOUR]}
    ref, cur, source = D.windows(T0 + 30 * HOUR, current_hours=1, reference_hours=24, champion_meta=meta)
    assert source == "champion_training" and ref == (T0, T0 + 6 * HOUR)
    assert cur == (T0 + 29 * HOUR, T0 + 30 * HOUR)


def test_windows_fall_back_to_the_trailing_day():
    now = T0 + 30 * HOUR
    ref, cur, source = D.windows(now, current_hours=1, reference_hours=24, champion_meta={})
    assert source == "trailing" and ref == (now - 25 * HOUR, now - HOUR) and cur == (now - HOUR, now)


def test_training_window_overlapping_current_falls_back():
    now = T0 + 30 * HOUR
    meta = {"window": [T0, now - HOUR // 2]}  # retrained 30 min ago on data that includes "current"
    ref, _, source = D.windows(now, current_hours=1, reference_hours=24, champion_meta=meta)
    assert source == "trailing" and ref[1] <= now - HOUR


@evidently
def test_run_writes_html_and_json_and_flags_the_shift(tmp_path):
    ledger = Ledger(tmp_path / "ledger.sqlite")
    now = T0 + 26 * HOUR
    fill_ledger(ledger, now - 25 * HOUR, 3000, seed=7)  # reference: the trailing day
    fill_ledger(ledger, now - HOUR, 1800, shift=2.0, seed=8)  # current: the last hour
    out = tmp_path / "reports"
    report = D.run(ledger, CFG, now, out, model=None, champion_meta={})
    assert report["status"] == "ok" and report["drifted"] is True
    assert report["reference_source"] == "trailing" and report["current_rows"] == 1800
    [html] = list(out.glob("drift-*.html"))
    [js] = list(out.glob("drift-*.json"))
    assert "<html" in html.read_text(encoding="utf-8").lower()
    assert json.loads(js.read_text(encoding="utf-8"))["drift_share"] == report["drift_share"]
    assert D.latest(out)["generated_ms"] == now


@evidently
def test_run_scores_both_windows_with_the_champion(tmp_path):
    from sklearn.linear_model import LogisticRegression

    ledger = Ledger(tmp_path / "ledger.sqlite")
    now = T0 + 26 * HOUR
    fill_ledger(ledger, now - 25 * HOUR, 3000, seed=9)
    fill_ledger(ledger, now - HOUR, 1800, seed=10)
    train = frame(500, seed=11)
    model = LogisticRegression().fit(train[NAMES], (train[NAMES[0]] > 1.0).astype(int))
    report = D.run(ledger, CFG, now, tmp_path / "r", model=model, champion_meta={})
    assert D.PREDICTION in report["columns"]


def test_run_without_evidently_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "available", lambda: False)
    ledger = Ledger(tmp_path / "ledger.sqlite")
    report = D.run(ledger, CFG, T0 + 26 * HOUR, tmp_path / "r", model=None, champion_meta={})
    assert report["status"] == "unavailable"
    assert D.latest(tmp_path / "r") is None


def test_latest_returns_the_newest_summary(tmp_path):
    for ts in (1, 3, 2):
        (tmp_path / f"drift-{ts:013d}.json").write_text(json.dumps({"generated_ms": ts}), encoding="utf-8")
    assert D.latest(tmp_path)["generated_ms"] == 3
    assert D.latest(tmp_path / "missing") is None


def test_clean_turns_non_finite_into_none():
    got = D.clean({"a": math.nan, "b": [math.inf, 1.0], "c": np.float64(2.0)})
    assert got == {"a": None, "b": [None, 1.0], "c": 2.0}


def test_old_reports_are_pruned_html_sooner_than_json(tmp_path):
    for ts in range(10):
        for ext in ("json", "html"):
            (tmp_path / f"drift-{ts:013d}.{ext}").write_text("{}", encoding="utf-8")
    D._prune(tmp_path, keep_json=5, keep_html=2)
    assert len(list(tmp_path.glob("*.json"))) == 5 and len(list(tmp_path.glob("*.html"))) == 2
    assert (tmp_path / f"drift-{9:013d}.html").exists()


class FakeTracker:
    def __init__(self):
        self.metrics, self.artifacts = {}, []

    @contextmanager
    def run(self, name, tags=None, nested=False):
        yield "run"

    def log_params(self, p):
        pass

    def log_metrics(self, m, step=None):
        self.metrics.update(m)

    def log_dict(self, d, name):
        pass

    def log_artifact(self, path):
        self.artifacts.append(path)


@evidently
def test_heal_service_writes_a_report_once_per_cadence(tmp_path):
    from sentinalops.heal.registry import ModelRegistry
    from sentinalops.live.heal_service import HealService

    ledger = Ledger(tmp_path / "ledger.sqlite")
    now = T0 + 26 * HOUR
    fill_ledger(ledger, now - 25 * HOUR, 3000, seed=12)
    fill_ledger(ledger, now - HOUR, 1800, shift=2.0, seed=13)
    tracker = FakeTracker()
    svc = HealService(CFG, ledger, ModelRegistry(tmp_path / "models"), tracker=tracker,
                      drift_report_dir=tmp_path / "drift", drift_report_every_min=60)
    svc.tick(now)
    first = svc.health()["drift_report"]
    assert first["status"] == "ok" and first["drifted"] is True
    assert tracker.metrics["drift_share"] >= 0.5 and len(tracker.artifacts) == 1
    assert svc.maybe_drift_report(now + 5 * 60_000) is None  # within the hour: no new report
    assert svc.maybe_drift_report(now + 61 * 60_000)["generated_ms"] == now + 61 * 60_000
    assert len(list((tmp_path / "drift").glob("drift-*.json"))) == 2


def test_heal_service_survives_a_broken_report(tmp_path, monkeypatch):
    from sentinalops.heal.registry import ModelRegistry
    from sentinalops.live.heal_service import HealService

    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(D, "run", boom)
    svc = HealService(CFG, Ledger(tmp_path / "l.sqlite"), ModelRegistry(tmp_path / "models"),
                      drift_report_dir=tmp_path / "drift")
    svc.tick(T0)
    assert svc.health()["drift_report"]["status"] == "failed"


def test_api_serves_the_latest_drift_summary(tmp_path):
    from fastapi.testclient import TestClient

    from sentinalops.config import Settings
    from sentinalops.serving.app import create_app

    client = TestClient(create_app(Settings(model_path=tmp_path / "m.joblib", data_dir=tmp_path)))
    assert client.get("/drift").json() == {"status": "none"}
    out = D.report_dir(Settings(data_dir=tmp_path))
    out.mkdir(parents=True)
    (out / "drift-0000000000005.json").write_text(json.dumps({"status": "ok", "generated_ms": 5}),
                                                  encoding="utf-8")
    assert client.get("/drift").json()["generated_ms"] == 5
