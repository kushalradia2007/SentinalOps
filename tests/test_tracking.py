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

