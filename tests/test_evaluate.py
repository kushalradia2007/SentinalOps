"""The evaluation harness end to end on synthetic recordings (plumbing, not model quality)."""

import json

import pytest

from pipeline_helpers import H0, make_events, write_recording
from sentinalops.config import get_domain_config
from sentinalops.training import evaluate as E
from sentinalops.training.relabel import load_recording, stress_reference

CFG = get_domain_config()
FAST = ["persistence_v1", "logit_v1", "lgbm_v1"]


def recording(tmp_path, hours, stress):
    depth, trades = make_events(H0, hours * 3600, stress=stress, seed=8)
    write_recording(tmp_path / "raw", depth, trades)
    table, depth_read, gaps = load_recording(tmp_path / "raw", tmp_path / "features", CFG)
    return table, stress_reference(depth_read, CFG.label_params()), gaps


@pytest.fixture(scope="module")
def ten_hours(tmp_path_factory):
    episodes = tuple((s, 45) for s in range(1500, 10 * 3600 - 600, 1500))
    return recording(tmp_path_factory.mktemp("ten"), 10, episodes)


def test_evaluate_end_to_end_writes_reports(ten_hours, tmp_path):
    table, ref, gaps = ten_hours
    report = E.evaluate(table, ref, gaps, CFG, FAST, n_folds=3, stress_share=0.01, min_train_s=2 * 3600)
    scored = [f for f in report["folds"] if "skipped" not in f]
    assert report["preliminary"] is True and len(scored) == 3
    for f in scored:
        assert {"depth_fraction", "spread_multiple", "use_spread"} <= set(f["label_params"])
        assert f["base_rate"]["eligible_ticks"] > 0 and "verdict" in f
        assert {"base_rate", "persistence_offline", *FAST} <= set(f["results"])
        assert f["results"]["lgbm_v1"]["fit_info"]["calibrated"] in (True, False)
    assert report["latency"]["lgbm_v1"]["p99"] is not None
    json.dumps(report, allow_nan=False)
    md = E.render_markdown(report)
    assert "PRELIMINARY" in md and "persistence_offline" in md and "oracle" in md.lower()
    for name in FAST:
        assert name in md


def test_main_writes_markdown_and_json(tmp_path):
    depth, trades = make_events(H0, 4 * 3600, stress=((2000, 60), (6000, 60), (9000, 60)), seed=9)
    write_recording(tmp_path / "raw", depth, trades)
    md, js = tmp_path / "results.md", tmp_path / "reports"
    E.main(["--data-dir", str(tmp_path / "raw"), "--table-dir", str(tmp_path / "features"),
            "--models", "persistence_v1,logit_v1", "--folds", "1", "--min-train-hours", "1",
            "--report", str(md), "--json-dir", str(js)])
    assert "PRELIMINARY" in md.read_text(encoding="utf-8")
    [out] = list(js.glob("eval-*.json"))
    assert json.loads(out.read_text(encoding="utf-8"))["folds"]


def test_fold_skipped_when_reference_too_short(ten_hours):
    table, ref, gaps = ten_hours
    report = E.evaluate(table, ref, gaps, CFG, ["persistence_v1"], n_folds=3, min_train_s=600)
    assert "at least 1000" in report["folds"][0]["skipped"]
    assert any("skipped" not in f for f in report["folds"][1:])


def test_quiet_fold_has_none_metrics(tmp_path):
    # stress only in the first two hours: thresholds fitted there are never crossed later
    table, ref, gaps = recording(tmp_path, 4, ((900, 60), (3000, 60), (5400, 60)))
    report = E.evaluate(table, ref, gaps, CFG, ["persistence_v1"], n_folds=2, min_train_s=2 * 3600)
    quiet = [f for f in report["folds"] if "skipped" not in f and f["test_positives"] == 0]
    assert quiet, report["folds"]
    assert quiet[0]["results"]["persistence_v1"]["ap"] is None
    json.dumps(report, allow_nan=False)


def _report(embargo_s=60):
    one = {"mean": 0.095, "std": 0.0, "folds": 1}
    four = {"mean": 0.041, "std": 0.01, "folds": 4}
    return {"generated": "2026-11-28T00:00:00+00:00", "rows": 10, "span_hours": 26.0, "preliminary": True,
            "stress_share": 0.01, "n_folds": 4, "min_train_hours": 6.0, "embargo_s": embargo_s,
            "models": ["logit_v1"], "latency": {}, "n_scored_folds": 4,
            "summary": {"logit_v1": {"ap": four, "lift": four, "brier": four, "recall_1pct": one,
                                     "caught_1pct": one}},
            "folds": []}


def test_summary_shows_partial_fold_counts_and_real_embargo():
    md = E.render_markdown(_report(embargo_s=90))
    assert "0.095 ± 0.000 (1/4)" in md and "0.041 ± 0.010 |" in md
    assert "90 s embargo" in md and "60 s embargo" not in md


def test_evaluate_rejects_a_model_with_wrong_inputs(ten_hours, monkeypatch):
    from sklearn.dummy import DummyClassifier

    from sentinalops import models

    class Bad:
        def fit(self, train, cfg, seed=0, params=None):
            return DummyClassifier().fit(train[CFG.feature_names[:3]], train["label"])

    monkeypatch.setattr(E, "get_recipe", lambda name: Bad() if name == "bad" else models.get_recipe(name))
    table, ref, gaps = ten_hours
    with pytest.raises(ValueError, match="feature"):
        E.evaluate(table, ref, gaps, CFG, ["bad"], n_folds=1, min_train_s=2 * 3600, measure_latency=False)


def test_base_rate_report_covers_exactly_the_scored_test_rows(ten_hours):
    import numpy as np

    table, ref, _ = ten_hours
    t = int(table["ts_ms"].max()) - 3600 * 1000
    gaps = np.array([[t, t + 20_000]], dtype=np.int64)  # a short logged outage in the last fold
    report = E.evaluate(table, ref, gaps, CFG, [], n_folds=2, min_train_s=2 * 3600, measure_latency=False)
    for f in [f for f in report["folds"] if "results" in f]:
        assert f["base_rate"]["eligible_ticks"] == f["test_rows"]
        assert f["base_rate"]["positives"] == f["test_positives"]


def test_persistence_offline_keeps_order_beyond_the_training_range():
    import numpy as np

    train = -np.linspace(0.5, 1.5, 1000)  # -depth_ratio on training ticks
    test = np.array([0.0, 0.2, 0.4])  # all thinner than anything seen in training
    s = E._smooth_score(train, test)
    assert np.all(np.diff(s) > 0) and np.all((s > 0) & (s < 1))


def test_report_renders_unsupervised_detectors():
    report = _report()
    op = {"threshold": 0.5, "alerts": 0, "precision": None, "recall": None, "false_alarms_per_hour": 0.0,
          "episodes": 3, "episodes_caught_share": None, "median_lead_s": None}
    result = {"ap": 0.1, "lift": 2.0, "roc_auc": 0.6, "brier": 0.2, "at_alert": op,
              "at_1pct_fpr": {**op, "oracle": True}, "fit_info": {"unsupervised": True, "trained_rows": 10}}
    report["folds"] = [{"fold": 0, "test": ["a", "b"], "label_params": {"depth_fraction": 0.3,
                        "spread_multiple": 3.0, "use_spread": False}, "test_rows": 10, "test_positives": 1,
                        "base_rate": {"episodes": 1}, "verdict": [], "results": {"iforest_v1": result}}]
    md = E.render_markdown(report)
    assert "| iforest_v1 |" in md and "unsupervised" in md


def test_replay_alerts_grades_episodes_per_tier():
    import numpy as np

    from sentinalops.config import AlertPolicyConfig

    pol = AlertPolicyConfig(close_after_ticks=3, cooldown_seconds=0)
    train_scores = np.linspace(0, 1, 10_000)  # watch >= 0.99, warning >= 0.998, critical >= 0.9995
    t0 = 1_763_200_800_000
    n = 7200
    ts = t0 + np.arange(n) * 1000
    p = np.full(n, 0.1)
    y = np.zeros(n)
    tto = np.full(n, np.nan)
    p[100:103] = 0.9995  # critical episode, stress follows -> hit
    y[100:103], tto[100:103] = 1, [20, 19, 18]
    p[5000:5002] = 0.991  # watch episode, nothing follows -> false alarm
    r = E.replay_alerts(p, ts, y, tto, train_scores, pol)
    assert r["all"]["episodes"] == 2 and r["all"]["hits"] == 1 and r["all"]["precision"] == 0.5
    assert r["critical"]["hits"] == 1 and r["watch"]["false_alarms"] == 1
    assert r["all"]["false_alarms_per_hour"] == pytest.approx(0.5, rel=0.01)  # 1 false alarm in 2 h
    assert r["critical"]["median_lead_s"] == 20


def test_evaluate_reports_alert_quality(ten_hours):
    table, ref, gaps = ten_hours
    report = E.evaluate(table, ref, gaps, CFG, ["logit_v2"], n_folds=2, min_train_s=2 * 3600,
                        measure_latency=False)
    scored = [f for f in report["folds"] if "results" in f]
    alerts = scored[0]["results"]["logit_v2"]["alerts"]
    assert {"watch", "warning", "critical", "all"} <= set(alerts)
    assert "alert_precision" in report["summary"]["logit_v2"]
    assert "Alert precision" in E.render_markdown(report)
