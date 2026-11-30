"""ADWIN drift monitoring on the live stream (chunk 29.2, 29.4): evidence, never a retrain trigger."""

import json

import pytest

pytest.importorskip("river")

from sentinalops.config import get_domain_config  # noqa: E402
from sentinalops.live.drift import DriftMonitor, read_drift  # noqa: E402
from sentinalops.schemas import FeatureTick, StressPrediction  # noqa: E402
from sentinalops.simulator.heal_sim import market  # noqa: E402

CFG = get_domain_config()
T0 = 1_763_200_800_000


def feed(monitor, table, start=0):
    hits = []
    for i, row in enumerate(table[CFG.feature_names].to_dict("records")):
        for stream in monitor.update(row, None, T0 + (start + i) * 1000):
            hits.append((start + i, stream))
    return hits


def test_adwin_flags_the_calm_to_volatile_shift_quickly():
    table = market([("calm", 60), ("volatile", 30)], T0)
    hits = feed(DriftMonitor(CFG), table)
    after = [i for i, _ in hits if i >= 3600]
    assert after and after[0] - 3600 <= 300, hits[:10]


def test_adwin_stays_quiet_on_a_calm_market():
    hits = feed(DriftMonitor(CFG), market([("calm", 120)], T0, seed=5))
    assert len(hits) <= 1, hits


def test_probability_stream_and_summary():
    m = DriftMonitor(CFG)
    for i in range(3000):
        m.update({}, 0.02, T0 + i * 1000)
    for i in range(3000, 3600):
        m.update({}, 0.6, T0 + i * 1000)
    s = m.summary()
    assert s["drifts"].get("probability", 0) >= 1 and s["last_drift_ms"] >= T0 + 3000 * 1000
    assert set(CFG.drift_watch) <= set(s["streams"])


def test_observe_reads_processor_outputs(tmp_path):
    m = DriftMonitor(CFG)
    feats = {n: 1.0 for n in CFG.feature_names}
    tick = FeatureTick(symbol="BTCUSDT", ts_ms=T0, features=feats)
    pred = StressPrediction(symbol="BTCUSDT", ts_ms=T0, horizon_s=30, probability=0.1, alert=False,
                            threshold=0.5, model_version="v1")
    m.observe([("features", tick), ("predictions", pred)])
    assert m.summary()["observed"] == 1


def test_drift_events_file_round_trip(tmp_path):
    m = DriftMonitor(CFG)
    m.events = [{"ts_ms": T0, "stream": "rel_spread"}]
    m.save(tmp_path / "drift.json")
    data = read_drift(tmp_path / "drift.json", since_ms=T0 - 1)
    assert data == [{"ts_ms": T0, "stream": "rel_spread"}]
    assert read_drift(tmp_path / "missing.json", since_ms=0) == []
    json.loads((tmp_path / "drift.json").read_text())


def test_live_pipeline_feeds_the_drift_monitor(tmp_path):
    import asyncio

    import joblib

    from pipeline_helpers import H0, make_events
    from sentinalops.data.pipeline import merge_events
    from sentinalops.data.recorder.messages import AGG_TRADE, DEPTH5
    from sentinalops.live.bus import TOPIC_OF_KIND, InMemoryBus
    from sentinalops.live.pipeline import PipelineStats, start_pipeline
    from sentinalops.serving.ledger import Ledger
    from sentinalops.serving.model import ChampionModel
    from sentinalops.simulator.regimes import make_ticks
    from sentinalops.stream.processor import StreamProcessor
    from sentinalops.stream.verifier import OutcomeVerifier
    from sentinalops.training.train_baseline import fit

    joblib.dump(fit(make_ticks("calm", 2000, seed=1)), tmp_path / "m.joblib")
    depth, trades = make_events(H0, 300, seed=3)
    order = merge_events(trades, depth)
    rows = {DEPTH5: depth.to_dict("records"), AGG_TRADE: trades.to_dict("records")}

    async def main():
        bus, drift = InMemoryBus(), DriftMonitor(CFG)
        proc = StreamProcessor(CFG, model=ChampionModel(tmp_path / "m.joblib", CFG.feature_names))
        tasks, _ = await start_pipeline(bus, proc, OutcomeVerifier(CFG), Ledger(tmp_path / "l.sqlite"),
                                        PipelineStats(drift=drift))
        for k, i in zip(order["kind"], order["row"], strict=True):
            await bus.publish(TOPIC_OF_KIND[k], "BTCUSDT", rows[k][i])
        await bus.drain()
        await bus.close()
        await asyncio.gather(*tasks)
        return drift, proc

    drift, proc = asyncio.run(main())
    assert drift.observed == proc.stats.feature_ticks > 100


def test_heal_health_reports_recent_drift_as_evidence_only(tmp_path):
    from sentinalops.heal.registry import ModelRegistry
    from sentinalops.live.heal_service import HealService
    from sentinalops.serving.ledger import Ledger

    m = DriftMonitor(CFG)
    m.events = [{"ts_ms": T0 - 3_600_000, "stream": "depth_top5"},  # outside the 60 min window
                {"ts_ms": T0 - 60_000, "stream": "rel_spread"}]
    m.save(tmp_path / "drift.json")
    svc = HealService(CFG, Ledger(tmp_path / "l.sqlite"), ModelRegistry(tmp_path / "m"),
                      drift_file=tmp_path / "drift.json")
    result = svc.tick(T0)
    assert result.action == "idle"  # drift alone never triggers a retrain
    assert svc.health()["recent_drift"] == {"rel_spread": 1}
