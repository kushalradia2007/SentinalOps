"""Latency and headroom of the live pipeline (TASKS 36.5), on synthetic Binance-like traffic.

Traffic: ``depth5@100ms`` (10 book snapshots a second) plus ``trades_per_s`` aggregate trades,
from ``simulator.raw_events``. The champion is a real model trained by ``common.quick_model``.

Three measurements:

1. **Processor cost**: ``StreamProcessor.on_event`` alone, event by event. Calls that emit a tick
   include computing the features and scoring them, so they are reported apart.
2. **Headroom**: the whole in-memory pipeline (bus, features, outcomes, ledger, alerts) replayed
   as fast as it goes, a simulated second at a time. ``x_realtime`` is simulated seconds per wall
   second: how far the pipeline is from falling behind a live feed.
3. **Live delay**: the same pipeline in real time. Events are published at their own (re-based)
   receive times and the wall clock drives ``advance``, as in production. Per prediction,
   ``tick_to_publish`` is publish time minus tick time; by design it is the 500 ms lateness
   allowance plus processing. Per event, ``event_to_prediction`` is publish time of the first tick
   that includes it minus its receive time: up to one cadence (1 s) of waiting for the tick to
   close, plus that.
"""

from __future__ import annotations

import asyncio
import tempfile
import time
from pathlib import Path

from sentinalops.loadtest.common import (
    machine,
    machine_line,
    percentiles,
    quick_model,
    run_label,
    write_report,
)

T0 = 1_763_200_800_000


def events(seconds: int, trades_per_s: float, seed: int = 11) -> list[tuple[str, dict]]:
    """(kind, row) in arrival order."""
    from sentinalops.data.pipeline import merge_events
    from sentinalops.data.recorder.messages import AGG_TRADE, DEPTH5
    from sentinalops.simulator.raw_events import make_events

    depth, trades = make_events(
        T0, seconds, snapshot_ms=100, trades_per_s=trades_per_s, stress=((seconds // 2, 40),), seed=seed
    )
    order = merge_events(trades, depth)
    rows = {DEPTH5: depth.to_dict("records"), AGG_TRADE: trades.to_dict("records")}
    return [(k, rows[k][i]) for k, i in zip(order["kind"], order["row"], strict=True)]


def processor_cost(cfg, model_path: Path, seq) -> dict:
    from sentinalops.serving.model import ChampionModel
    from sentinalops.stream.processor import PREDICTIONS_TOPIC, StreamProcessor

    proc = StreamProcessor(cfg, model=ChampionModel(model_path, cfg.feature_names))
    plain, ticking = [], []
    started = time.perf_counter()
    for kind, row in seq:
        t = time.perf_counter()
        out = proc.on_event(kind, row)
        dt = (time.perf_counter() - t) * 1000
        (ticking if any(topic == PREDICTIONS_TOPIC for topic, _ in out) else plain).append(dt)
    wall = time.perf_counter() - started
    return {
        "events": len(seq),
        "events_per_s": round(len(seq) / wall, 1),
        "predictions": len(ticking),
        "event_ms": percentiles(plain),
        "event_with_tick_ms": percentiles(ticking),
    }


def _components(cfg, model_path: Path, ledger_path: Path):
    from sentinalops.live.alerts import AlertManager
    from sentinalops.serving.ledger import Ledger
    from sentinalops.serving.model import ChampionModel
    from sentinalops.stream.processor import StreamProcessor
    from sentinalops.stream.verifier import OutcomeVerifier

    proc = StreamProcessor(cfg, model=ChampionModel(model_path, cfg.feature_names))
    alerts = AlertManager(cfg.alert_policy, cfg.symbol, cfg.prediction_cadence_seconds)
    return proc, OutcomeVerifier(cfg), Ledger(ledger_path), alerts


async def _headroom(cfg, model_path: Path, seq, work: Path) -> dict:
    from sentinalops.live.bus import TOPIC_OF_KIND, InMemoryBus
    from sentinalops.live.pipeline import clock_step, start_pipeline

    proc, verifier, ledger, alerts = _components(cfg, model_path, work / "headroom.sqlite")
    bus = InMemoryBus()
    tasks, stats = await start_pipeline(bus, proc, verifier, ledger, alerts=alerts, champion=proc.model)
    by_second: dict[int, list] = {}
    for kind, row in seq:
        by_second.setdefault(row["recv_time_ms"] // 1000, []).append((kind, row))
    first, last = min(by_second), max(by_second)
    started = time.perf_counter()
    for s in range(first, last + 1):
        for kind, row in by_second.get(s, []):
            await bus.publish(TOPIC_OF_KIND[kind], row["symbol"], row)
        await bus.drain()
        await clock_step(bus, proc, verifier, (s + 1) * 1000, stats)
        await bus.drain()
    wall = time.perf_counter() - started
    await bus.close()
    await asyncio.gather(*tasks)
    simulated = last - first + 1
    return {
        "simulated_s": simulated,
        "wall_s": round(wall, 2),
        "x_realtime": round(simulated / wall, 1),
        "events_per_s": round(len(seq) / wall, 1),
        "ledger_predictions": stats.ledger_predictions,
        "bus_drops": dict(bus.drops),
        "worker_errors": stats.worker_errors,
    }


def warmup_seconds(cfg) -> int:
    """The processor emits nothing until the feed has been continuous for its longest window."""
    return int(max(cfg.feature_windows_seconds)) + 5


async def _live(cfg, model_path: Path, seq, work: Path) -> dict:
    """Real time. The first ``warmup_seconds`` of traffic are replayed instantly (re-based into the
    past) so the processor is warm when the timed part starts; only later events and ticks count."""
    from sentinalops.live.bus import TOPIC_OF_KIND, InMemoryBus
    from sentinalops.live.pipeline import PipelineStats, clock_loop, start_pipeline
    from sentinalops.stream.processor import PREDICTIONS_TOPIC

    proc, verifier, ledger, alerts = _components(cfg, model_path, work / "live.sqlite")
    bus = InMemoryBus()
    probe = await bus.subscribe([PREDICTIONS_TOPIC], group="probe")
    tasks, stats = await start_pipeline(
        bus, proc, verifier, ledger, PipelineStats(), alerts=alerts, champion=proc.model
    )
    now = lambda: int(time.time() * 1000)  # noqa: E731
    boundary_src = seq[0][1]["recv_time_ms"] + warmup_seconds(cfg) * 1000
    shift = now() + 300 - boundary_src  # warm-up events land in the past, the rest in the future
    boundary = boundary_src + shift
    published: dict[int, int] = {}

    async def watch() -> None:
        async for _, msg in probe:
            published.setdefault(msg["ts_ms"], now())

    def rebased(row: dict) -> dict:
        row = {**row, "recv_time_ms": int(row["recv_time_ms"]) + shift}
        if "event_time_ms" in row:
            row["event_time_ms"] = int(row["event_time_ms"]) + shift
            row["trade_time_ms"] = int(row["trade_time_ms"]) + shift
        return row

    watcher = asyncio.create_task(watch())
    timed = []
    for kind, row in seq:  # warm-up: all at once, in order, before the clock runs (nothing is late)
        if row["recv_time_ms"] + shift > boundary:
            timed.append((kind, rebased(row)))
        else:
            await bus.publish(TOPIC_OF_KIND[kind], row["symbol"], rebased(row))
    await bus.drain()
    clock = asyncio.create_task(clock_loop(bus, proc, verifier, now, stats))  # 1 s, as in production
    recv = []
    for kind, row in timed:
        delay = (row["recv_time_ms"] - now()) / 1000
        if delay > 0:
            await asyncio.sleep(delay)
        await bus.publish(TOPIC_OF_KIND[kind], row["symbol"], row)
        recv.append(row["recv_time_ms"])
    await asyncio.sleep(2.0)  # let the last ticks close
    clock.cancel()
    await bus.close()
    await asyncio.gather(*tasks, watcher, return_exceptions=True)
    step = cfg.prediction_cadence_seconds * 1000
    ticks = {t: at for t, at in published.items() if t > boundary}
    tick_delay = [at - t for t, at in sorted(ticks.items())]
    event_delay = []
    for r in recv:
        tick = -(-r // step) * step  # the first tick at or after the event includes it
        if tick in ticks:
            event_delay.append(ticks[tick] - r)
    return {
        "seconds": round((recv[-1] - recv[0]) / 1000, 1) if recv else 0,
        "events": len(recv),
        "predictions": len(ticks),
        "warmup_s": warmup_seconds(cfg),
        "tick_to_publish_ms": percentiles(tick_delay),
        "event_to_prediction_ms": percentiles(event_delay),
        "late_events": dict(proc.stats.late),
        "bus_drops": dict(bus.drops),
    }


def run_pipeline(
    out_dir: Path,
    headroom_s: int = 1800,
    live_s: int = 120,
    trades_per_s: float = 20.0,
    model: Path | None = None,
    name: str | None = None,
) -> dict:
    from sentinalops.config import get_domain_config

    cfg = get_domain_config()
    work = Path(tempfile.mkdtemp(prefix="sentinalops-pipebench-"))
    model = model or quick_model(work / "champion.joblib")
    long_seq = events(headroom_s, trades_per_s)
    print(
        f"traffic: {len(long_seq) / headroom_s:.1f} events/s (depth 10/s + trades {trades_per_s}/s)",
        flush=True,
    )
    report = {
        "traffic": {"depth_per_s": 10, "trades_per_s": trades_per_s},
        "processor": processor_cost(cfg, model, long_seq),
    }
    print(f"processor: {report['processor']['events_per_s']} events/s", flush=True)
    report["headroom"] = asyncio.run(_headroom(cfg, model, long_seq, work))
    print(f"headroom: {report['headroom']['x_realtime']}x real time", flush=True)
    live_seq = events(live_s + warmup_seconds(cfg), trades_per_s, seed=12)
    report["live"] = asyncio.run(_live(cfg, model, live_seq, work))
    print(f"live: tick->publish p99 {report['live']['tick_to_publish_ms']['p99']} ms", flush=True)
    report["machine"] = machine()
    name = name or f"pipeline-{run_label()}"
    _, md = write_report(out_dir, name, report, render(report))
    print(f"report: {md}")
    return report


def render(r: dict) -> str:
    m, p, h, lv = r["machine"], r["processor"], r["headroom"], r["live"]

    def row(label, d):
        return f"| {label} | {d['n']} | {d['p50']} | {d['p95']} | {d['p99']} | {d['max']} |"

    return "\n".join(
        [
            f"# Pipeline latency ({run_label()})",
            "",
            f"Machine: {machine_line(m)}.",
            f"Traffic: depth snapshots {r['traffic']['depth_per_s']}/s plus "
            f"{r['traffic']['trades_per_s']} trades/s.",
            "",
            "| Measure | n | p50 ms | p95 ms | p99 ms | max ms |",
            "|---|---|---|---|---|---|",
            row("processor: one event (no tick)", p["event_ms"]),
            row("processor: event that closes a tick (features + score)", p["event_with_tick_ms"]),
            row("live: tick time -> prediction published", lv["tick_to_publish_ms"]),
            row("live: market event -> its prediction published", lv["event_to_prediction_ms"]),
            "",
            f"Processor alone: {p['events_per_s']} events/s. Whole pipeline (bus, features, outcomes, "
            f"ledger, alerts): {h['x_realtime']}x real time ({h['events_per_s']} events/s over "
            f"{h['simulated_s']} simulated "
            f"seconds), bus drops {h['bus_drops'] or 0}, worker errors {h['worker_errors']}.",
            f"Live run: {lv['seconds']} s, {lv['events']} events, {lv['predictions']} predictions, "
            "late events "
            f"{sum(lv['late_events'].values())}, bus drops {lv['bus_drops'] or 0}.",
            "",
            "Tick -> publish includes the 500 ms lateness allowance by design; "
            "event -> prediction adds up to one "
            "1 s cadence of waiting for the event's tick to close.",
            "",
        ]
    )
