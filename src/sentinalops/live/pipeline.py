"""Live pipeline workers: thin async loops around the existing processor, verifier and ledger.

```
raw_trades, raw_depth ──► features_worker (StreamProcessor) ──► features, predictions
features              ──► online_store_writer (Feast/Redis, optional)
raw_depth            ──► outcomes_worker (OutcomeVerifier)  ──► outcomes
predictions, outcomes ──► ledger_writer (Ledger, SQLite)
clock: advance(now) on processor and verifier, so ticks keep coming while the feed is silent
```

No feature or label logic lives here; it is all in ``StreamProcessor`` / ``OutcomeVerifier``,
which the online/offline consistency tests already guard. A ``predictions`` message carries the
features it was scored on, so the ledger writer never joins topics (Kafka does not order across
topics). Prediction ids are deterministic per (symbol, tick, model version).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass, field

from sentinalops.live.bus import KIND_OF_TOPIC, Bus, stable_prediction_id
from sentinalops.logging import get_logger
from sentinalops.schemas import FeatureTick, OutcomeLabel, StressPrediction
from sentinalops.serving.ledger import Ledger
from sentinalops.stream.processor import FEATURES_TOPIC, PREDICTIONS_TOPIC, StreamProcessor
from sentinalops.stream.verifier import OUTCOMES_TOPIC, OutcomeVerifier

log = get_logger("sentinalops.live")


@dataclass
class PipelineStats:
    published: dict[str, int] = field(default_factory=dict)
    ledger_predictions: int = 0
    ledger_outcomes: int = 0
    ledger_errors: int = 0
    worker_errors: int = 0
    last_probability: float | None = None
    last_model_version: str | None = None
    drift: object | None = None  # a DriftMonitor (live/drift.py), fed every processed tick
    alert_manager: object | None = None  # an AlertManager (live/alerts.py), for the health line
    feast_writes: int = 0  # online feature-store rows written (newest tick per symbol per batch)
    feast_errors: int = 0
    feast_last_tick_ms: int | None = None
    metrics: object | None = None  # a PipelineMetrics (metrics.py), fed every processor output batch

    def count(self, topic: str) -> None:
        self.published[topic] = self.published.get(topic, 0) + 1


async def publish_processor_outputs(bus: Bus, outputs: list, stats: PipelineStats) -> None:
    """Publish a processor's outputs; predictions carry their tick's features and a stable id."""
    if stats.metrics is not None and outputs:
        stats.metrics.observe(outputs)  # never raises
    if stats.drift is not None and outputs:
        try:
            stats.drift.observe(outputs)
        except Exception as e:  # noqa: BLE001 - monitoring must never stop scoring
            log.warning("drift monitor failed", extra={"error": repr(e)[:200]})
    features: dict[int, dict[str, float]] = {}
    scored: set[int] = set()  # the processor emits the champion's prediction first, then the shadow's
    for topic, msg in outputs:
        if topic == FEATURES_TOPIC:
            assert isinstance(msg, FeatureTick)
            features[msg.ts_ms] = msg.features
            value = msg.model_dump(mode="json")
        else:
            assert topic == PREDICTIONS_TOPIC and isinstance(msg, StressPrediction)
            msg = msg.model_copy(update={
                "prediction_id": stable_prediction_id(msg.symbol, msg.ts_ms, msg.model_version)})
            role = "shadow" if msg.ts_ms in scored else "champion"
            scored.add(msg.ts_ms)
            value = {**msg.model_dump(mode="json"), "features": features.get(msg.ts_ms), "role": role}
            stats.last_probability, stats.last_model_version = msg.probability, msg.model_version
        await bus.publish(topic, msg.symbol, value)
        stats.count(topic)


async def publish_outcomes(bus: Bus, outcomes: list[OutcomeLabel], stats: PipelineStats) -> None:
    for o in outcomes:
        await bus.publish(OUTCOMES_TOPIC, o.symbol, o.model_dump(mode="json"))
        stats.count(OUTCOMES_TOPIC)


async def features_worker(bus: Bus, sub, processor: StreamProcessor, stats: PipelineStats) -> None:
    async for topic, row in sub:
        try:
            outputs = processor.on_event(KIND_OF_TOPIC[topic], row)
        except Exception as e:  # noqa: BLE001 - one bad row must not stop the pipeline
            stats.worker_errors += 1
            log.error("features worker failed on a row", extra={"error": repr(e)})
            continue
        await publish_processor_outputs(bus, outputs, stats)


async def outcomes_worker(bus: Bus, sub, verifier: OutcomeVerifier, stats: PipelineStats) -> None:
    async for topic, row in sub:
        try:
            outcomes = verifier.on_event(KIND_OF_TOPIC[topic], row)
        except Exception as e:  # noqa: BLE001
            stats.worker_errors += 1
            log.error("outcomes worker failed on a row", extra={"error": repr(e)})
            continue
        await publish_outcomes(bus, outcomes, stats)


def _write_batch(ledger: Ledger, batch: list[tuple[str, dict]]) -> tuple[int, int]:
    preds, outs = [], []
    for topic, value in batch:
        if topic == PREDICTIONS_TOPIC:
            value = dict(value)
            features = value.pop("features", None)
            value.pop("role", None)
            preds.append((StressPrediction(**value), features))
        else:
            outs.append(OutcomeLabel(**value))
    return ledger.add_many(preds, outs)


async def ledger_writer(sub, ledger: Ledger, stats: PipelineStats, max_batch: int = 1000) -> None:
    """Write what has arrived in one SQLite transaction, off the event loop.

    A pump moves messages into a bounded local queue; the writer takes everything waiting there
    (up to ``max_batch``) per transaction, so a burst costs one commit instead of one per message.
    """
    pending: asyncio.Queue = asyncio.Queue(maxsize=10_000)
    end = object()

    async def pump() -> None:
        try:
            async for msg in sub:
                await pending.put(msg)
        finally:
            await pending.put(end)

    pump_task = asyncio.create_task(pump())
    done = False
    while not done:
        batch = [await pending.get()]
        while not pending.empty() and len(batch) < max_batch:
            batch.append(pending.get_nowait())
        if batch[-1] is end:
            batch.pop()
            done = True
        if not batch:
            continue
        try:
            added_p, added_o = await asyncio.to_thread(_write_batch, ledger, batch)
        except Exception as e:  # noqa: BLE001 - keep writing; the error is counted and logged
            stats.ledger_errors += 1
            log.error("ledger write failed", extra={"messages": len(batch), "error": repr(e)})
            continue
        stats.ledger_predictions += added_p
        stats.ledger_outcomes += added_o
    await pump_task


async def alerts_worker(bus: Bus, sub, manager, ledger: Ledger | None, champion,
                        stats: PipelineStats) -> None:
    """Champion predictions -> alert episodes; ``open``/``escalate`` events are explained (SHAP)."""
    from collections import deque

    from sentinalops.explain import explain

    background: deque[dict] = deque(maxlen=manager.policy.explain_background)
    seen = 0
    async for _topic, value in sub:
        if value.get("role", "champion") != "champion":
            continue
        feats = value.get("features") or {}
        seen += 1
        if feats and seen % 10 == 1:  # a thin sample of recent ticks: the permutation background
            background.append(feats)
        pred = StressPrediction(**{k: v for k, v in value.items() if k not in ("features", "role")})
        for event in manager.update(pred, feats):
            if event.kind in ("open", "escalate") and feats and champion is not None:
                try:
                    model, _ = champion.current()
                    exp = await asyncio.to_thread(explain, model, feats, list(background),
                                                  manager.policy.explain_top_k)
                    event.drivers, event.explain_method = exp.drivers, exp.method
                except Exception as e:  # noqa: BLE001 - alerts flow even if an explanation fails
                    log.warning("alert explanation failed", extra={"error": repr(e)[:200]})
            payload = event.to_dict()
            await bus.publish("alerts", event.symbol, payload)
            stats.count("alerts")
            if ledger is not None:
                try:
                    await asyncio.to_thread(ledger.add_alert_events, [payload])
                except Exception as e:  # noqa: BLE001
                    stats.ledger_errors += 1
                    log.error("alert write failed", extra={"error": repr(e)[:200]})


async def clock_step(bus: Bus, processor: StreamProcessor | None, verifier: OutcomeVerifier | None,
                     now_ms: int, stats: PipelineStats) -> None:
    """Move the watermarks to ``now_ms`` and publish whatever ticks became due (None = not here)."""
    if processor is not None:
        await publish_processor_outputs(bus, processor.advance(now_ms), stats)
    if verifier is not None:
        await publish_outcomes(bus, verifier.advance(now_ms), stats)


async def clock_loop(bus: Bus, processor: StreamProcessor | None, verifier: OutcomeVerifier | None,
                     now_ms: Callable[[], int], stats: PipelineStats, interval_s: float = 1.0) -> None:
    while True:
        await asyncio.sleep(interval_s)
        await clock_step(bus, processor, verifier, now_ms(), stats)


async def online_store_writer(sub, online, stats: PipelineStats, max_batch: int = 1000) -> None:
    """Feature ticks -> the online feature store (Feast/Redis), off the scoring path.

    Takes everything waiting (up to ``max_batch``) per write; ``online.write`` keeps only the newest
    tick per symbol, since the store holds one vector per symbol. A failed write is counted and
    logged, never raised: the next tick, a second later, overwrites it anyway.
    """
    pending: asyncio.Queue = asyncio.Queue(maxsize=10_000)
    end = object()

    async def pump() -> None:
        try:
            async for msg in sub:
                if pending.full():
                    pending.get_nowait()  # a slow store must never back up the bus: newest wins
                await pending.put(msg)
        finally:
            await pending.put(end)

    pump_task = asyncio.create_task(pump())
    done = False
    while not done:
        batch = [await pending.get()]
        while not pending.empty() and len(batch) < max_batch:
            batch.append(pending.get_nowait())
        if batch[-1] is end:
            batch.pop()
            done = True
        ticks = [{"symbol": v["symbol"], "ts_ms": int(v["ts_ms"]), "features": v["features"]}
                 for _, v in batch if v.get("features")]
        if not ticks:
            continue
        try:
            written = await asyncio.to_thread(online.write, ticks)
        except Exception as e:  # noqa: BLE001 - the feature store must never stop the pipeline
            stats.feast_errors += 1
            if stats.feast_errors in (1, 10, 100) or stats.feast_errors % 1000 == 0:
                log.warning("online feature store write failed",
                            extra={"errors": stats.feast_errors, "error": repr(e)[:200]})
            continue
        stats.feast_writes += written
        stats.feast_last_tick_ms = max(stats.feast_last_tick_ms or 0, max(t["ts_ms"] for t in ticks))
    await pump_task


async def start_pipeline(
    bus: Bus,
    processor: StreamProcessor | None,
    verifier: OutcomeVerifier | None,
    ledger: Ledger | None,
    stats: PipelineStats | None = None,
    alerts=None,
    champion=None,
    online=None,
) -> tuple[list[asyncio.Task], PipelineStats]:
    """Subscribe every worker first (so nothing published afterwards is missed), then start them.

    Pass ``None`` for a component another process runs (Kafka mode). The tasks end when the bus
    is closed.
    """
    stats = stats or PipelineStats()
    plan = []
    if processor is not None:
        plan.append((features_worker, ["raw_trades", "raw_depth"], "features", (bus,), (processor, stats)))
    if verifier is not None:
        plan.append((outcomes_worker, ["raw_depth"], "outcomes", (bus,), (verifier, stats)))
    if ledger is not None:
        plan.append((ledger_writer, [PREDICTIONS_TOPIC, OUTCOMES_TOPIC], "ledger", (), (ledger, stats)))
    if alerts is not None:
        stats.alert_manager = alerts
        plan.append((alerts_worker, [PREDICTIONS_TOPIC], "alerts", (bus,), (alerts, ledger, champion, stats)))
    if online is not None:
        plan.append((online_store_writer, [FEATURES_TOPIC], "featurestore", (), (online, stats)))
    subs = [await bus.subscribe(topics, group=group) for _, topics, group, _, _ in plan]
    tasks = [asyncio.create_task(fn(*pre, sub, *post), name=group)
             for (fn, _, group, pre, post), sub in zip(plan, subs, strict=True)]
    return tasks, stats
