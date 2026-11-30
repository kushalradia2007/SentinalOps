"""MLflow tracking: a fail-safe wrapper, tested against a throwaway SQLite store (no server)."""

import logging
import os

import numpy as np
import pytest

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
mlflow = pytest.importorskip("mlflow")

from sentinalops.config import get_domain_config  # noqa: E402
from sentinalops.simulator.regimes import make_ticks  # noqa: E402
from sentinalops.tracking import Tracker  # noqa: E402
from sentinalops.training.train_baseline import fit  # noqa: E402

CFG = get_domain_config()


def sqlite_uri(tmp_path) -> str:
    return "sqlite:///" + str((tmp_path / "mlflow.db").resolve()).replace("\\", "/")


@pytest.fixture(scope="module")
def model():
    return fit(make_ticks("calm", 2000, seed=1))


def test_disabled_tracker_is_noop(tmp_path, model):
    t = Tracker("", "x")
    assert not t.enabled
    with t.run("r") as run_id:
        assert run_id is None
        assert t.log_params({"a": 1}) is None and t.log_metrics({"m": 1.0}) is None
        assert t.log_model(model) is None
    assert list(tmp_path.iterdir()) == []


def test_logs_params_metrics_and_model_to_sqlite(tmp_path, model):
    t = Tracker(sqlite_uri(tmp_path), "sentinalops-test")
    X = make_ticks("calm", 50, seed=2)[CFG.feature_names]
    with t.run("r1", tags={"kind": "test"}) as run_id:
        t.log_params({"recipe": "gbm_v1"})
        t.log_metrics({"ap": 0.5})
        uri = t.log_model(model, tags={"sentinal_model_name": "gbm_v1"})
    assert run_id and uri
    run = mlflow.MlflowClient(sqlite_uri(tmp_path)).get_run(run_id)
    assert run.data.params["recipe"] == "gbm_v1" and run.data.metrics["ap"] == 0.5
    mlflow.set_tracking_uri(sqlite_uri(tmp_path))
    loaded = mlflow.pyfunc.load_model(uri)
    np.testing.assert_allclose(np.asarray(loaded.predict(X)), model.predict_proba(X)[:, 1])


def test_unreachable_server_never_raises(model, caplog):
    t = Tracker("http://127.0.0.1:9", "x", timeout_s=2)
    with caplog.at_level(logging.WARNING):
        with t.run("r") as run_id:
            assert t.log_metrics({"m": 1.0}) is None
            assert t.log_model(model) is None
    assert run_id is None
    assert any("mlflow" in r.getMessage().lower() for r in caplog.records)


def test_nan_and_none_metrics_skipped(tmp_path):
    t = Tracker(sqlite_uri(tmp_path), "sentinalops-test")
    with t.run("r") as run_id:
        t.log_metrics({"ok": 1.0, "nan": float("nan"), "none": None})
    m = mlflow.MlflowClient(sqlite_uri(tmp_path)).get_run(run_id).data.metrics
    assert m == {"ok": 1.0}


def test_mlflow_missing_means_noop(monkeypatch, model):
    import sys

    monkeypatch.setitem(sys.modules, "mlflow", None)
    t = Tracker("sqlite:///whatever.db", "x")
    assert not t.enabled and t.log_model(model) is None



def _runs(uri, experiment):
    client = mlflow.MlflowClient(uri)
    exp = client.get_experiment_by_name(experiment)
    return [] if exp is None else client.search_runs([exp.experiment_id])


def test_train_cli_logs_run_and_model(tmp_path, monkeypatch):
    from sentinalops.training import train

    uri = sqlite_uri(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    train.main(["--rows", "3000", "--out", str(tmp_path / "champion.joblib")])
    [run] = _runs(uri, "sentinalops-train")
    assert run.data.params["model"] == "gbm_v1" and "holdout_ap" in run.data.metrics
    assert run.data.tags.get("model.sentinal_model_name") == "gbm_v1"


def test_evaluate_logs_parent_and_child_runs(tmp_path, monkeypatch):
    from pipeline_helpers import H0, make_events, write_recording
    from sentinalops.training import evaluate

    uri = sqlite_uri(tmp_path)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    depth, trades = make_events(H0, 4 * 3600, stress=((2000, 60), (6000, 60), (9000, 60)), seed=9)
    write_recording(tmp_path / "raw", depth, trades)
    evaluate.main(["--data-dir", str(tmp_path / "raw"), "--table-dir", str(tmp_path / "features"),
                   "--models", "persistence_v1,logit_v2", "--folds", "2", "--min-train-hours", "1",
                   "--report", str(tmp_path / "results.md"), "--json-dir", str(tmp_path / "reports")])
    runs = _runs(uri, "sentinalops-evaluate")
    parents = [r for r in runs if "mlflow.parentRunId" not in r.data.tags]
    children = [r for r in runs if "mlflow.parentRunId" in r.data.tags]
    assert len(parents) == 1 and parents[0].data.params["preliminary"] == "True"
    names = {c.data.tags["model"] for c in children}
    assert {"persistence_v1", "logit_v2", "base_rate", "persistence_offline"} <= names
    child = next(c for c in children if c.data.tags["model"] == "logit_v2")
    history = mlflow.MlflowClient(uri).get_metric_history(child.info.run_id, "fold_ap")
    assert history and all(isinstance(m.step, int) for m in history)
    arts = {a.path for a in mlflow.MlflowClient(uri).list_artifacts(parents[0].info.run_id)}
    assert "results.md" in arts and "report.json" in arts


def _heal_story(tmp_path, tracker):
    from sentinalops.config import DomainConfig
    from sentinalops.heal import controller as C
    from sentinalops.heal.registry import ModelRegistry
    from sentinalops.serving.ledger import Ledger
    from sentinalops.simulator import heal_sim as S
    from sentinalops.training.train_baseline import train

    t0, base = 1_763_200_800_000, get_domain_config()
    heal = {**base.heal.model_dump(), "metrics_window_minutes": 20, "min_matured_labels": 1500,
            "cooldown_minutes": 20, "shadow_minutes": 20}
    cfg = DomainConfig(**{**base.model_dump(), "retrain_window_hours": 1, "heal": heal})
    model, ap = train(make_ticks("calm", 20_000, seed=7))
    table = S.market([("calm", 90), ("volatile", 150)], t0)
    reg, led = ModelRegistry(tmp_path / "reg"), Ledger(tmp_path / "l.sqlite")
    c = C.HealController(cfg, led, reg, S.matured_table(table, 30), tracker=tracker)
    c.bootstrap(model, ap, t0)
    return S.run(cfg, table, reg, led, c, step_minutes=5)


def test_heal_attempt_logged_with_gates(tmp_path):
    uri = sqlite_uri(tmp_path)
    steps = _heal_story(tmp_path, Tracker(uri, "sentinalops-heal"))
    outcomes = [s.result.action for s in steps if s.result.action.startswith("retrained")]
    runs = _runs(uri, "sentinalops-heal")
    assert len(runs) == len(outcomes) >= 1
    promoted = [r for r in runs if r.data.tags.get("outcome") == "promoted"]
    assert promoted, [r.data.tags for r in runs]
    run = promoted[0]
    assert run.data.metrics["gate_beats_persistence_passed"] == 1.0
    assert "gate_improves_current_regime_value" in run.data.metrics and "live_ap" in run.data.metrics
    arts = {a.path for a in mlflow.MlflowClient(uri).list_artifacts(run.info.run_id)}
    assert {"gate_report.md", "gate_report.json"} <= arts
    exp = mlflow.MlflowClient(uri).get_experiment_by_name("sentinalops-heal")
    models = mlflow.MlflowClient(uri).search_logged_models([exp.experiment_id])
    assert any(m.source_run_id == run.info.run_id for m in models)  # MLflow 3: models link to runs
    assert run.data.tags["sentinal_version"].startswith("v")


def test_heal_works_when_mlflow_is_down(tmp_path):
    steps = _heal_story(tmp_path, Tracker("http://127.0.0.1:9", "sentinalops-heal", timeout_s=1))
    assert any(s.result.action == "retrained_promoted" for s in steps)


def test_console_that_cannot_print_mlflows_emoji_does_not_pause_tracking(tmp_path, monkeypatch):
    """Against an HTTP server MLflow prints a run link with an emoji; a cp1252 console can't encode it."""
    import io
    import sys

    real_end = mlflow.end_run

    def end_run_that_prints(*a, **k):
        print("\U0001f3c3 View run at http://example")  # what MLflow does for HTTP tracking URIs
        return real_end(*a, **k)

    monkeypatch.setattr(mlflow, "end_run", end_run_that_prints)
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(io.BytesIO(), encoding="cp1252"))
    t = Tracker(sqlite_uri(tmp_path), "sentinalops-test")
    with t.run("r1"):
        pass
    with t.run("r2") as second:
        t.log_metrics({"m": 1.0})
    assert second is not None, "tracking must not be paused by a console encoding error"
    assert mlflow.MlflowClient(sqlite_uri(tmp_path)).get_run(second).data.metrics == {"m": 1.0}
