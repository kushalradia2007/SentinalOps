"""Feast feature store: generated definitions, offline export, point-in-time frames, online store, API."""

import asyncio

import joblib
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("feast")

from pipeline_helpers import H0, make_events, write_recording  # noqa: E402
from sentinalops.config import Settings, get_domain_config  # noqa: E402
from sentinalops.featurestore import definitions as F  # noqa: E402
from sentinalops.featurestore import offline as O  # noqa: E402
from sentinalops.featurestore import store as S  # noqa: E402
from sentinalops.training.relabel import load_recording  # noqa: E402

CFG = get_domain_config()
NAMES = CFG.feature_names


@pytest.fixture(scope="module")
def table(tmp_path_factory):
    """A real two-hour feature table built by the offline pipeline (the frozen format)."""
    root = tmp_path_factory.mktemp("rec")
    depth, trades = make_events(H0, 2 * 3600 + 600, stress=((1500, 45),), seed=31)
    write_recording(root / "raw", depth, trades)
    tbl, _, _ = load_recording(root / "raw", root / "features", CFG)
    assert len(tbl) > 1000
    return root / "features", tbl


def settings(tmp_path, kind="sqlite"):
    return Settings(data_dir=tmp_path, model_path=tmp_path / "m.joblib", feast_online=kind)


def tick(ts_ms, value, symbol="BTCUSDT"):
    return {"symbol": symbol, "ts_ms": ts_ms, "features": dict.fromkeys(NAMES, value)}


# ---- definitions ---------------------------------------------------------------------------------

def test_definitions_follow_the_domain_config(tmp_path):
    entity, view = F.definitions(CFG, tmp_path / "offline")
    assert entity.join_key == "symbol" and view.name == F.FEATURE_VIEW
    fields = [f.name for f in view.schema]
    assert sorted(fields) == sorted([*NAMES, F.TICK_TS]) and len(fields) == len(NAMES) + 1
    assert view.ttl.total_seconds() == CFG.stale_data_seconds


def test_feast_frame_is_utc_and_keeps_the_exact_tick(table):
    _, tbl = table
    out = F.to_feast_frame(tbl.head(5), NAMES)
    assert str(out["event_timestamp"].dt.tz) == "UTC"
    assert out[F.TICK_TS].tolist() == tbl["ts_ms"].head(5).tolist()
    assert list(out.columns) == ["symbol", "event_timestamp", F.TICK_TS, *NAMES]


def test_redis_url_becomes_a_feast_connection_string():
    assert S.redis_connection("redis://localhost:6379") == "localhost:6379"
    assert S.redis_connection("redis://redis:6380/2") == "redis:6380,db=2"
    assert S.redis_connection("redis://:s3cret@10.0.0.5:6379/0") == "10.0.0.5:6379,db=0,password=s3cret"


def test_settings_read_feast_online_and_reject_unknown_kinds():
    assert Settings.from_env({"FEAST_ONLINE": "redis"}).feast_online == "redis"
    assert Settings.from_env({}).feast_online == ""
    with pytest.raises(ValueError):
        Settings(feast_online="bigtable")


def test_store_is_off_without_feast_online(tmp_path):
    with pytest.raises(S.FeatureStoreUnavailable, match="FEAST_ONLINE"):
        S.open_store(settings(tmp_path, ""), CFG)


def test_open_store_is_idempotent(tmp_path):
    S.open_store(settings(tmp_path), CFG)
    store = S.open_store(settings(tmp_path), CFG)  # second start on the same registry
    assert [v.name for v in store.list_feature_views()] == [F.FEATURE_VIEW]


# ---- offline export and point-in-time frames ----------------------------------------------------

def test_export_writes_one_file_per_hour_and_skips_unchanged(table, tmp_path):
    table_dir, tbl = table
    first = O.export(table_dir, tmp_path / "offline", NAMES)
    hours = list(table_dir.glob("date=*/hour=*.parquet"))
    assert first["written"] == len(hours) and first["rows"] == len(tbl)
    again = O.export(table_dir, tmp_path / "offline", NAMES)
    assert again["written"] == 0 and again["skipped"] == first["written"]


def test_training_frame_equals_the_table_row_for_row(table, tmp_path):
    table_dir, tbl = table
    s = settings(tmp_path)
    O.export(table_dir, S.offline_dir(s), NAMES)
    store = S.open_store(s, CFG)
    sample = tbl.iloc[::97].reset_index(drop=True)
    frame = O.training_frame(store, sample[["symbol", "ts_ms"]], S.offline_dir(s), CFG)
    assert frame["ts_ms"].tolist() == sample["ts_ms"].tolist()
    assert frame[F.TICK_TS].tolist() == sample["ts_ms"].tolist()
    np.testing.assert_allclose(frame[NAMES].to_numpy(float), sample[NAMES].to_numpy(float), equal_nan=True)


def test_training_frame_never_returns_a_future_tick(table, tmp_path):
    table_dir, tbl = table
    s = settings(tmp_path)
    O.export(table_dir, S.offline_dir(s), NAMES)
    store = S.open_store(s, CFG)
    later = tbl.iloc[100:400:50].reset_index(drop=True)
    asked = later["ts_ms"] - 1  # one millisecond before each tick
    frame = O.training_frame(store, pd.DataFrame({"symbol": later["symbol"], "ts_ms": asked}),
                             S.offline_dir(s), CFG)
    assert (frame[F.TICK_TS] < later["ts_ms"]).all() and (frame[F.TICK_TS] <= asked).all()


def test_training_frame_answers_gap_queries_with_nan(table, tmp_path):
    table_dir, tbl = table
    s = settings(tmp_path)
    O.export(table_dir, S.offline_dir(s), NAMES)
    store = S.open_store(s, CFG)
    last = int(tbl["ts_ms"].max())
    asked = pd.DataFrame({"symbol": "BTCUSDT", "ts_ms": [int(tbl["ts_ms"].iloc[10]), last + 600_000]})
    frame = O.training_frame(store, asked, S.offline_dir(s), CFG)  # must not crash in Feast's Dask join
    assert frame[F.TICK_TS].iloc[0] == tbl["ts_ms"].iloc[10]
    assert pd.isna(frame[F.TICK_TS].iloc[1]) and frame[NAMES].iloc[1].isna().all()


def test_materialize_fills_the_online_store(table, tmp_path):
    table_dir, tbl = table
    s = settings(tmp_path)
    O.export(table_dir, S.offline_dir(s), NAMES)
    online = S.OnlineFeatures(S.open_store(s, CFG), CFG)
    O.materialize(online.store, int(tbl["ts_ms"].min()), int(tbl["ts_ms"].max()) + 1)
    features, ts = online.read("BTCUSDT")
    assert ts == int(tbl["ts_ms"].max())
    assert features[NAMES[0]] == pytest.approx(float(tbl[NAMES[0]].iloc[-1]), nan_ok=True)


# ---- online store -------------------------------------------------------------------------------

def test_online_write_keeps_the_newest_tick_per_symbol(tmp_path):
    online = S.OnlineFeatures(S.open_store(settings(tmp_path), CFG), CFG)
    written = online.write([tick(H0 + 2000, 2.0), tick(H0 + 1000, 1.0), tick(H0 + 3000, 3.0),
                            tick(H0 + 500, 9.0, symbol="ETHUSDT")])
    assert written == 2  # one row per symbol, not one per tick
    features, ts = online.read("BTCUSDT")
    assert ts == H0 + 3000 and features[NAMES[0]] == 3.0 and len(features) == len(NAMES)
    assert online.read("SOLUSDT") is None


def test_online_write_ignores_an_older_tick(tmp_path):
    online = S.OnlineFeatures(S.open_store(settings(tmp_path), CFG), CFG)
    online.write([tick(H0 + 5000, 5.0)])
    online.write([tick(H0 + 4000, 4.0)])  # a late message must not roll the vector back
    assert online.read("BTCUSDT")[1] == H0 + 5000


def test_redis_online_store_round_trip(tmp_path, monkeypatch):
    fakeredis = pytest.importorskip("fakeredis")
    import feast.infra.online_stores.redis as feast_redis

    server = fakeredis.FakeServer()
    monkeypatch.setattr(feast_redis, "Redis", lambda *a, **k: fakeredis.FakeRedis(server=server))
    online = S.OnlineFeatures(S.open_store(settings(tmp_path, "redis"), CFG), CFG)
    online.write([tick(H0 + 1000, 1.5)])
    features, ts = online.read("BTCUSDT")
    assert ts == H0 + 1000 and features[NAMES[-1]] == 1.5
    assert fakeredis.FakeRedis(server=server).keys()  # it really went through the Redis store


# ---- live writer --------------------------------------------------------------------------------

class FlakyOnline:
    def __init__(self, fail_first=0):
        self.calls, self.fail_first = [], fail_first

    def write(self, ticks):
        self.calls.append(list(ticks))
        if len(self.calls) <= self.fail_first:
            raise ConnectionError("redis down")
        return len({t["symbol"] for t in ticks})


def test_online_writer_batches_and_survives_failures():
    from sentinalops.live.bus import InMemoryBus
    from sentinalops.live.pipeline import PipelineStats, online_store_writer

    async def go():
        bus, stats, online = InMemoryBus(), PipelineStats(), FlakyOnline(fail_first=1)
        sub = await bus.subscribe(["features"], group="featurestore")
        task = asyncio.create_task(online_store_writer(sub, online, stats))
        for i in range(5):
            await bus.publish("features", "BTCUSDT", {**tick(H0 + i * 1000, float(i)), "kind": "features"})
        await bus.drain()
        await asyncio.sleep(0.05)
        await bus.publish("features", "BTCUSDT", tick(H0 + 9000, 9.0))
        await bus.drain()
        await bus.close()
        await task
        return stats, online

    stats, online = asyncio.run(go())
    assert stats.feast_errors == 1 and stats.feast_writes >= 1
    assert stats.feast_last_tick_ms == H0 + 9000
    assert sum(len(c) for c in online.calls) == 6  # every tick reached a write call; none blocked scoring


def test_pipeline_role_runs_the_writer_only_when_feast_is_on(tmp_path):
    from sentinalops.live.runner import roles_for

    assert "featurestore" not in roles_for("pipeline", settings(tmp_path, ""))
    assert "featurestore" in roles_for("pipeline", settings(tmp_path, "redis"))
    assert roles_for("featurestore", settings(tmp_path, "redis")) == {"featurestore"}


# ---- API ----------------------------------------------------------------------------------------

@pytest.fixture
def api(tmp_path):
    from fastapi.testclient import TestClient

    from sentinalops.serving.app import create_app
    from sentinalops.simulator.regimes import make_ticks
    from sentinalops.training.train_baseline import fit

    s = settings(tmp_path)
    joblib.dump(fit(make_ticks("calm", 4000, seed=3)), s.model_path)
    online = S.OnlineFeatures(S.open_store(s, CFG), CFG)
    clock = {"now": H0}
    return TestClient(create_app(s, now_ms=lambda: clock["now"])), online, clock, s


def test_online_score_records_the_tick_time_once(api):
    from sentinalops.live.bus import stable_prediction_id
    from sentinalops.serving.ledger import Ledger
    from sentinalops.simulator.regimes import example_ticks

    client, online, clock, s = api
    calm, _ = example_ticks()
    online.write([{"symbol": "BTCUSDT", "ts_ms": H0, "features": calm}])
    clock["now"] = H0 + 1200
    first = client.post("/score/online", json={"symbol": "BTCUSDT"}).json()
    second = client.post("/score/online", json={"symbol": "BTCUSDT"}).json()
    assert first["ts_ms"] == H0 and first["feature_age_ms"] == 1200
    assert first["prediction_id"] == stable_prediction_id("BTCUSDT", H0, first["model_version"])
    assert second["prediction_id"] == first["prediction_id"]
    assert len(Ledger(s.data_dir / "ledger.sqlite").predictions()) == 1  # one tick, one ledger row
    got = client.get("/features/BTCUSDT").json()
    assert got["ts_ms"] == H0 and got["features"] == pytest.approx(calm)


def test_online_score_refuses_a_stale_vector(api):
    client, online, clock, _ = api
    online.write([tick(H0, 1.0)])
    clock["now"] = H0 + S.max_age_ms(CFG) + 1
    r = client.post("/score/online", json={"symbol": "BTCUSDT"})
    assert r.status_code == 503 and "stale" in r.json()["detail"]


def test_online_endpoints_are_503_when_off_or_missing(tmp_path):
    from fastapi.testclient import TestClient

    from sentinalops.serving.app import create_app

    off = TestClient(create_app(settings(tmp_path, "")))
    assert off.post("/score/online", json={"symbol": "BTCUSDT"}).status_code == 503
    assert off.get("/features/BTCUSDT").status_code == 503
    assert off.get("/health").status_code == 200  # Feast never blocks startup
    on = TestClient(create_app(settings(tmp_path / "on")))
    assert on.get("/features/BTCUSDT").status_code == 404  # nothing written for it yet


def test_online_endpoints_are_503_when_redis_is_down(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from sentinalops.serving.app import create_app

    def down(self, symbol):
        raise ConnectionError("Error 111 connecting to localhost:6379")

    monkeypatch.setattr(S.OnlineFeatures, "read", down)
    client = TestClient(create_app(settings(tmp_path)))
    r = client.get("/features/BTCUSDT")
    assert r.status_code == 503 and "unreachable" in r.json()["detail"]


def test_feast_leaves_prometheus_in_process_mode(tmp_path):
    import os

    online = S.OnlineFeatures(S.open_store(settings(tmp_path), CFG), CFG)
    online.write([tick(H0, 1.0)])
    online.read("BTCUSDT")
    assert "PROMETHEUS_MULTIPROC_DIR" not in os.environ  # else every later metric is file-backed and shared
    assert "PROMETHEUS_MULTIPROCESS_DIR" not in os.environ


def test_cli_apply_and_export(table, tmp_path, monkeypatch, capsys):
    import json

    from sentinalops.featurestore.__main__ import main

    table_dir, _ = table
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("FEAST_ONLINE", "sqlite")
    main(["apply"])
    assert json.loads(capsys.readouterr().out)["applied"] == [F.FEATURE_VIEW]
    main(["export", "--table-dir", str(table_dir)])
    assert json.loads(capsys.readouterr().out)["written"] >= 2
