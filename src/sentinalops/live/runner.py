"""Run the live pipeline (or one of its roles) until SIGINT/SIGTERM.

Roles: ``pipeline`` = feed + features + outcomes + ledger in one process. With the Kafka bus each
can also run alone (``feed``, ``features``, ``outcomes``, ``ledger``, ``featurestore``). With
``FEAST_ONLINE`` set, ``pipeline`` also writes feature ticks to the online feature store. The
heal loop is always a separate process (``live/heal_service.py``).
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import signal
import time
from pathlib import Path

from sentinalops.config import DomainConfig, Settings
from sentinalops.data.recorder import RecorderConfig
from sentinalops.live.feed import BinanceFeed
from sentinalops.live.health import pipeline_health
from sentinalops.live.pipeline import clock_loop, start_pipeline
from sentinalops.logging import get_logger
from sentinalops.serving.ledger import Ledger
from sentinalops.serving.model import ChampionModel
from sentinalops.stream.processor import StreamProcessor
from sentinalops.stream.verifier import OutcomeVerifier

log = get_logger("sentinalops.live")
ROLES = {"pipeline": {"feed", "features", "outcomes", "ledger"}}


def roles_for(role: str, settings: Settings) -> set[str]:
    """The components this process runs. The feature-store writer joins ``pipeline`` when Feast is on."""
    roles = set(ROLES.get(role, {role}))
    if role == "pipeline" and settings.feast_online:
        roles.add("featurestore")
    return roles


def open_online(cfg: DomainConfig, settings: Settings, required: bool):
    """The online feature store, or None. Alone (``--role featurestore``) a failure is fatal."""
    from sentinalops.featurestore.store import FeatureStoreUnavailable, OnlineFeatures, open_store

    try:
        return OnlineFeatures(open_store(settings, cfg), cfg)
    except FeatureStoreUnavailable as e:
        if required:
            raise
        log.warning("feature store off for this run", extra={"reason": str(e)})
        return None


def make_bus(kind: str, settings: Settings):
    if kind == "kafka":
        from sentinalops.live.kafka_bus import KafkaBus

        return KafkaBus(settings.kafka_broker)
    from sentinalops.live.bus import InMemoryBus

    return InMemoryBus()


def now_ms() -> int:
    return int(time.time() * 1000)


def _install_stop(stop: asyncio.Event) -> None:
    loop = asyncio.get_running_loop()
    for name in ("SIGINT", "SIGTERM"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            loop.add_signal_handler(sig, stop.set)
        except NotImplementedError:  # Windows
            signal.signal(sig, lambda *_: loop.call_soon_threadsafe(stop.set))


def build_components(roles: set[str], cfg: DomainConfig, settings: Settings):
    """(processor, verifier, ledger) for the roles this process runs; None for the others."""
    names = cfg.feature_names
    registry_root = Path(settings.model_path).parent
    proc = verifier = ledger = None
    if "features" in roles:
        proc = StreamProcessor(cfg, model=ChampionModel(settings.model_path, names),
                               shadow=ChampionModel(registry_root / "shadow.joblib", names),
                               alert_threshold=settings.effective_threshold(cfg))  # honours ALERT_THRESHOLD
    if "outcomes" in roles:
        verifier = OutcomeVerifier(cfg)
    if "ledger" in roles:
        ledger = Ledger(Path(settings.data_dir) / "ledger.sqlite")
    return proc, verifier, ledger


def metrics_addr() -> str:
    """Where the metrics endpoints bind: localhost unless ``METRICS_ADDR`` says otherwise (containers)."""
    return os.environ.get("METRICS_ADDR", "127.0.0.1")


def setup_pipeline_metrics(port: int, proc, verifier, stats, bus, feed, cfg: DomainConfig,
                           settings: Settings):
    """Per-tick metrics plus the scrape-time collector, served on ``port``. Returns the registry."""
    from prometheus_client import CollectorRegistry

    from sentinalops.metrics import PipelineCollector, PipelineMetrics, serve

    registry = CollectorRegistry()
    anomaly = ChampionModel(Path(settings.model_path).parent / "anomaly.joblib", cfg.feature_names)
    stats.metrics = PipelineMetrics(registry, settings.effective_threshold(cfg), anomaly=anomaly)
    registry.register(PipelineCollector(proc, verifier, stats, bus, feed, cfg.stale_ms))
    serve(registry, port, metrics_addr())
    return registry


async def run_live(role: str, bus_kind: str, cfg: DomainConfig, settings: Settings, data_dir: Path,
                   record: bool, health_interval_s: float, metrics_port: int = 0) -> None:
    """Run until SIGINT/SIGTERM. If any component stops on its own, shut down and raise."""
    roles = roles_for(role, settings)
    registry_root = Path(settings.model_path).parent
    bus = make_bus(bus_kind, settings)
    feed = None
    proc, verifier, ledger = build_components(roles, cfg, settings)
    from sentinalops.live.drift import DriftMonitor
    from sentinalops.live.pipeline import PipelineStats

    drift = DriftMonitor(cfg) if proc is not None else None
    drift_file = Path(settings.data_dir) / "drift.json"
    from sentinalops.live.alerts import AlertManager

    alerts = (AlertManager(cfg.alert_policy, cfg.symbol, cfg.prediction_cadence_seconds)
              if proc is not None else None)
    online = open_online(cfg, settings, required=role == "featurestore") if "featurestore" in roles else None
    tasks, stats = await start_pipeline(bus, proc, verifier, ledger, PipelineStats(drift=drift),
                                        alerts=alerts, champion=proc.model if proc is not None else None,
                                        online=online)
    if "feed" in roles:
        feed = BinanceFeed(bus, RecorderConfig(symbols=(cfg.symbol,), data_dir=data_dir), record=record)
    if metrics_port:
        setup_pipeline_metrics(metrics_port, proc, verifier, stats, bus, feed, cfg, settings)

    stop = asyncio.Event()
    _install_stop(stop)
    side = []
    if proc is not None or verifier is not None:
        side.append(asyncio.create_task(clock_loop(bus, proc, verifier, now_ms, stats), name="clock"))

    async def health() -> None:
        while True:
            await asyncio.sleep(health_interval_s)
            log.info("live health", extra=pipeline_health(proc, verifier, stats, bus, feed, registry_root))
            if drift is not None and drift.enabled:
                drift.save(drift_file)  # the heal service reads recent drift from here

    side.append(asyncio.create_task(health(), name="health"))
    feed_task = asyncio.create_task(feed.run(), name="feed") if feed is not None else None
    log.info("live started", extra={"role": role, "bus": bus_kind, "roles": sorted(roles),
                                    "model_path": str(settings.model_path), "record": record})
    stop_task = asyncio.create_task(stop.wait())
    watched = [stop_task, *tasks, *side] + ([feed_task] if feed_task else [])
    done, _ = await asyncio.wait(watched, return_when=asyncio.FIRST_COMPLETED)
    failed = [t for t in done if t is not stop_task]
    if failed:  # nothing should end on its own: shut down and exit non-zero so systemd restarts us
        t = failed[0]
        err = t.exception() if not t.cancelled() else None
        log.error("live component stopped", extra={"component": t.get_name(), "error": repr(err)})

    stop_task.cancel()
    if feed is not None:
        feed.request_stop()
        await asyncio.gather(feed_task, return_exceptions=True)
    for t in side:
        t.cancel()
    await asyncio.gather(*side, return_exceptions=True)
    await bus.close()
    with contextlib.suppress(TimeoutError):
        await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 30)
    log.info("live stopped", extra=pipeline_health(proc, verifier, stats, bus, feed, registry_root))
    if failed:
        t = failed[0]
        err = t.exception() if not t.cancelled() else None
        raise RuntimeError(f"live component {t.get_name()!r} stopped: {err!r}") from err
