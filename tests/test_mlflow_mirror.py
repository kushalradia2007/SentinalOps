"""The MLflow registry mirrors the file registry (which stays in charge of serving)."""

import os

import pytest

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
mlflow = pytest.importorskip("mlflow")

from sentinalops.heal.mlflow_mirror import NAME, RegistryMirror  # noqa: E402
from sentinalops.heal.registry import ModelRegistry  # noqa: E402
from sentinalops.simulator.regimes import make_ticks  # noqa: E402
from sentinalops.tracking import Tracker  # noqa: E402
from sentinalops.training.train_baseline import fit  # noqa: E402

T0 = 1_763_200_800_000


def sqlite_uri(tmp_path) -> str:
    return "sqlite:///" + str((tmp_path / "mlflow.db").resolve()).replace("\\", "/")


@pytest.fixture(scope="module")
def models():
    return fit(make_ticks("calm", 1500, seed=1)), fit(make_ticks("volatile", 1500, seed=2))


def alias(uri, name):
    client = mlflow.MlflowClient(uri)
    try:
        return client.get_model_version_by_alias(NAME, name).tags["sentinal_version"]
    except mlflow.exceptions.MlflowException:
        return None


def test_promote_shadow_rollback_mirrored(tmp_path, models):
    uri = sqlite_uri(tmp_path)
    reg = ModelRegistry(tmp_path / "reg", on_event=RegistryMirror(Tracker(uri, "sentinalops-registry")))
    v1 = reg.register(models[0], {"holdout_ap": 0.5}, T0)
    v2 = reg.register(models[1], {"holdout_ap": 0.6}, T0 + 1)
    reg.promote(v1, T0, "bootstrap")
    assert alias(uri, "champion") == "v001" and alias(uri, "shadow") is None
    reg.promote(v2, T0 + 10, "heal", shadow_ms=60_000)
    assert (alias(uri, "champion"), alias(uri, "shadow")) == ("v002", "v001")
    reg.rollback(T0 + 20, "worse")
    assert (alias(uri, "champion"), alias(uri, "shadow")) == ("v001", None)
    versions = mlflow.MlflowClient(uri).search_model_versions(f"name='{NAME}'")
    assert sorted(v.tags["sentinal_version"] for v in versions) == [v1, v2]


def test_rejected_challenger_alias(tmp_path, models):
    uri = sqlite_uri(tmp_path)
    reg = ModelRegistry(tmp_path / "reg", on_event=RegistryMirror(Tracker(uri, "sentinalops-registry")))
    reg.promote(reg.register(models[0], {}, T0), T0, "bootstrap")
    v2 = reg.register(models[1], {"gates_passed": False}, T0 + 5)
    reg.log_event(T0 + 5, "rejected", version=v2, champion="v001")
    assert alias(uri, "challenger") == "v002" and alias(uri, "champion") == "v001"
    mv = mlflow.MlflowClient(uri).get_model_version_by_alias(NAME, "challenger")
    assert mv.tags.get("gates") == "failed"


def test_sync_backfills_existing_registry_in_order(tmp_path, models):
    uri = sqlite_uri(tmp_path)
    reg = ModelRegistry(tmp_path / "reg")  # built before MLflow existed
    reg.promote(reg.register(models[0], {}, T0), T0, "bootstrap")
    v2 = reg.register(models[1], {}, T0 + 1)
    reg.promote(v2, T0 + 2, "heal", shadow_ms=60_000)
    mirror = RegistryMirror(Tracker(uri, "sentinalops-registry"))
    changes = mirror.sync(reg)
    assert any("v001" in c for c in changes) and any("v002" in c for c in changes)
    assert (alias(uri, "champion"), alias(uri, "shadow")) == ("v002", "v001")
    found = mlflow.MlflowClient(uri).search_model_versions(f"name='{NAME}'")
    versions = sorted(found, key=lambda v: int(v.version))
    assert [v.tags["sentinal_version"] for v in versions] == ["v001", "v002"]
    assert mirror.sync(reg) == []  # nothing left to do


def test_mirror_failure_does_not_break_registry(tmp_path, models):
    def broken(kind, details):
        raise RuntimeError("mlflow exploded")

    reg = ModelRegistry(tmp_path / "reg", on_event=broken)
    v1 = reg.register(models[0], {}, T0)
    reg.promote(v1, T0, "bootstrap")
    assert reg.state().champion == "v001" and reg.champion_path.exists()


def test_sync_cli(tmp_path, models, monkeypatch, capsys):
    from sentinalops.heal import mlflow_mirror

    uri = sqlite_uri(tmp_path)
    reg = ModelRegistry(tmp_path / "reg")
    reg.promote(reg.register(models[0], {}, T0), T0, "bootstrap")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    mlflow_mirror.main(["sync", "--registry", str(tmp_path / "reg")])
    assert "v001" in capsys.readouterr().out and alias(uri, "champion") == "v001"
