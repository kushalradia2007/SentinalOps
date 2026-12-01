"""Alert policy: budget-based tiers and alert episodes (chunk 35)."""

import numpy as np
import pytest
from pydantic import ValidationError

from sentinalops.config import AlertPolicyConfig, DomainConfig, get_domain_config
from sentinalops.live.alerts import AlertManager, TierThresholds
from sentinalops.schemas import StressPrediction

CFG = get_domain_config()
T0 = 1_763_200_800_000


def policy(**kw) -> AlertPolicyConfig:
    base = {"min_scores": 100, "refresh_ticks": 10, "close_after_ticks": 3, "cooldown_seconds": 5}
    return AlertPolicyConfig(**{**base, **kw})


def pred(i, p, version="v001"):
    return StressPrediction(symbol="BTCUSDT", ts_ms=T0 + i * 1000, horizon_s=30, probability=p, alert=False,
                            threshold=0.5, model_version=version)


def test_config_defaults_and_validation():
    pol = CFG.alert_policy
    assert [t.name for t in pol.tiers] == ["watch", "warning", "critical"]
    assert [t.budget for t in pol.tiers] == [0.01, 0.002, 0.0005]
    with pytest.raises(ValidationError, match="budgets must decrease"):
        AlertPolicyConfig(tiers=[{"name": "a", "budget": 0.001, "warmup_probability": 0.3},
                                 {"name": "b", "budget": 0.01, "warmup_probability": 0.5}])
    assert isinstance(CFG, DomainConfig)


def test_warmup_uses_probabilities_then_quantiles():
    th = TierThresholds(policy())
    assert th.thresholds() == {"watch": 0.30, "warning": 0.50, "critical": 0.70} and th.warm is False
    rng = np.random.default_rng(0)
    for p in rng.random(2000):
        th.add(p, "v001")
    t = th.thresholds()
    assert th.warm and t["watch"] == pytest.approx(0.99, abs=0.01)
    assert t["watch"] < t["warning"] < t["critical"] and th.tier(1.0) == "critical" and th.tier(0.5) is None


def test_thresholds_reset_when_the_model_changes():
    th = TierThresholds(policy())
    for p in np.linspace(0, 1, 500):
        th.add(p, "v001")
    assert th.warm
    th.add(0.1, "v002")
    assert not th.warm and th.thresholds()["watch"] == 0.30


def test_episode_open_escalate_close_and_cooldown():
    m = AlertManager(policy(), "BTCUSDT")
    seq = [0.1, 0.35, 0.36, 0.8, 0.2, 0.2, 0.2, 0.1, 0.4, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.45]
    events = []
    for i, p in enumerate(seq):
        events += [(i, e.kind, e.tier) for e in m.update(pred(i, p), {})]
    assert events[0] == (1, "open", "watch")
    assert (3, "escalate", "critical") in events
    assert (6, "close", "critical") in events  # 3 calm ticks after the last alerting tick
    assert not any(k == "open" and i == 8 for i, k, _ in events)  # inside the 5 s cooldown
    assert (15, "open", "watch") in events  # cooldown over
    ids = {e.alert_id for e in m.history}
    assert len(ids) == 2


def test_alert_id_is_stable_and_shadow_ignored():
    a, b = AlertManager(policy(), "BTCUSDT"), AlertManager(policy(), "BTCUSDT")
    ea = a.update(pred(1, 0.9), {})
    eb = b.update(pred(1, 0.9), {})
    assert ea[0].alert_id == eb[0].alert_id
    m = AlertManager(policy(), "BTCUSDT")
    m.update(pred(1, 0.9, "v001"), {})
    assert m.update(pred(1, 0.95, "v000-shadow"), {}, champion=False) == []


# ---- ledger: alert events, episodes and outcomes -------------------------------------------------------
def _events(m, seq, start=0):
    out = []
    for i, p in enumerate(seq, start=start):
        out += m.update(pred(i, p), {})
    return out


def test_alert_events_are_append_only_and_idempotent(tmp_path):
    import sqlite3

    from sentinalops.serving.ledger import Ledger

    led = Ledger(tmp_path / "l.sqlite")
    events = _events(AlertManager(policy(), "BTCUSDT"), [0.1, 0.9, 0.1, 0.1, 0.1])
    assert led.add_alert_events([e.to_dict() for e in events]) == 2
    assert led.add_alert_events([e.to_dict() for e in events]) == 0  # replayed: nothing new
    with sqlite3.connect(tmp_path / "l.sqlite") as db:
        with pytest.raises(sqlite3.DatabaseError, match="append-only"):
            db.execute("DELETE FROM alert_events")


def test_episodes_fold_events_and_grade_outcomes(tmp_path):
    from sentinalops.schemas import OutcomeLabel
    from sentinalops.serving.ledger import Ledger

    led = Ledger(tmp_path / "l.sqlite")
    m = AlertManager(policy(cooldown_seconds=0), "BTCUSDT")
    seq = [0.1, 0.4, 0.8, 0.1, 0.1, 0.1] + [0.1] * 4 + [0.6, 0.1, 0.1, 0.1] + [0.1] * 3 + [0.35]
    evs = _events(m, seq)
    evs[0].drivers = [{"feature": "depth_change_30s", "text": "book thinning"}]
    led.add_alert_events([e.to_dict() for e in evs])
    # outcomes: stress after the first episode's ticks; the second matured calm; the third not yet matured
    led.add_outcomes([OutcomeLabel(symbol="BTCUSDT", ts_ms=T0 + i * 1000, horizon_s=30, label=int(i == 2))
                      for i in range(0, 16)])
    eps = led.alert_episodes(T0, T0 + 60_000)
    assert [e["tier"] for e in eps] == ["critical", "warning", "watch"]
    assert [e["outcome"] for e in eps] == ["hit", "false_alarm", "pending"]
    assert eps[0]["drivers"][0]["text"] == "book thinning" and eps[0]["peak_probability"] == 0.8
    assert eps[2]["end_ms"] is None


# ---- live pipeline and API ------------------------------------------------------------------------------
def test_live_replay_opens_explained_episodes(tmp_path):
    import asyncio

    import joblib

    from pipeline_helpers import H0, make_events
    from sentinalops.data.pipeline import merge_events
    from sentinalops.data.recorder.messages import AGG_TRADE, DEPTH5
    from sentinalops.live.bus import TOPIC_OF_KIND, InMemoryBus
    from sentinalops.live.pipeline import start_pipeline
    from sentinalops.serving.ledger import Ledger
    from sentinalops.serving.model import ChampionModel
    from sentinalops.simulator.regimes import make_ticks
    from sentinalops.stream.processor import StreamProcessor
    from sentinalops.stream.verifier import OutcomeVerifier
    from sentinalops.training.train_baseline import fit

    pytest.importorskip("shap")
    joblib.dump(fit(make_ticks("calm", 4000, seed=1)), tmp_path / "m.joblib")
    depth, trades = make_events(H0, 900, stress=((300, 40), (650, 40)), seed=4)
    order = merge_events(trades, depth)
    rows = {DEPTH5: depth.to_dict("records"), AGG_TRADE: trades.to_dict("records")}
    # budget tiers warm up after 50 ticks: they work even though this model's probabilities are tiny
    low = policy(min_scores=50)
    champ = ChampionModel(tmp_path / "m.joblib", CFG.feature_names)
    led = Ledger(tmp_path / "l.sqlite")

    async def main():
        bus = InMemoryBus()
        sub = await bus.subscribe(["alerts"], group="test")
        manager = AlertManager(low, "BTCUSDT")
        tasks, _ = await start_pipeline(bus, StreamProcessor(CFG, model=champ), OutcomeVerifier(CFG), led,
                                        alerts=manager, champion=champ)
        for k, i in zip(order["kind"], order["row"], strict=True):
            await bus.publish(TOPIC_OF_KIND[k], "BTCUSDT", rows[k][i])
        await bus.drain()
        await bus.close()
        await asyncio.gather(*tasks)
        return [m async for m in sub]

    published = asyncio.run(main())
    episodes = led.alert_episodes(0)
    assert episodes and published and {t for t, _ in published} == {"alerts"}
    explained = [e for e in episodes if e["drivers"]]
    assert explained and explained[0]["explain_method"] == "tree"
    assert all(d["text"] for d in explained[0]["drivers"])


def test_api_alerts_and_explain(tmp_path):
    import joblib
    from fastapi.testclient import TestClient

    from sentinalops.config import Settings
    from sentinalops.serving.app import create_app
    from sentinalops.serving.ledger import Ledger
    from sentinalops.simulator.regimes import example_ticks, make_ticks
    from sentinalops.training.train_baseline import fit

    pytest.importorskip("shap")
    joblib.dump(fit(make_ticks("calm", 4000, seed=3)), tmp_path / "m.joblib")
    settings = Settings(model_path=tmp_path / "m.joblib", data_dir=tmp_path / "data")
    client = TestClient(create_app(settings))
    events = _events(AlertManager(policy(), "BTCUSDT"), [0.1, 0.9, 0.1, 0.1, 0.1])
    Ledger(tmp_path / "data" / "ledger.sqlite").add_alert_events([e.to_dict() for e in events])
    r = client.get("/alerts", params={"since_ms": T0}).json()
    assert len(r["episodes"]) == 1 and r["episodes"][0]["tier"] == "critical"
    calm, stressed = example_ticks()
    out = client.post("/explain", json={"symbol": "BTCUSDT", "ts_ms": T0, "features": stressed}).json()
    assert out["method"] == "tree" and len(out["drivers"]) == 3 and 0 <= out["probability"] <= 1
