"""The heal service: the self-healing loop as its own process (``python -m sentinalops.live --role heal``).

Every ``interval_min`` it runs ``HealController.tick(now)``, with the training table read from the
prediction ledger (``heal/ledger_table.py``). It never touches the bus: it reads the ledger and
writes the file registry, and the live pipeline hot-reloads ``champion.joblib`` on promotion.

**Bootstrap and manual upgrades.** If ``champion.joblib`` is not the registry's champion (no
registry yet, or the file was replaced by hand, e.g. ``python -m sentinalops.training.train``),
it is registered as a new version and promoted, with the holdout AP the training command stamped
on it as the reference for degradation. Without that stamp the reference is NaN and the loop
will never call the model degraded, so a warning is logged.

Retraining runs single-threaded (the CLI caps OpenMP/BLAS threads) so the live pipeline keeps a CPU.

**Live quality (chunk 39).** After every cycle the service scores the champion, and the
persistence baseline (``baseline.joblib`` next to the champion, if present), on the matured
predictions of the metrics window (``heal/quality.py``). The snapshot feeds the health line and
the Prometheus gauges; it never decides anything.

**Drift reports.** At most once every ``drift_report_every_min`` the service also writes an
Evidently drift report (``monitoring/drift_report.py``) of the last hour against the champion's
training window. It is evidence in the health line and in MLflow, never a reason to retrain.
"""

from __future__ import annotations

import asyncio
import math
import time
from pathlib import Path

import joblib

from sentinalops.config import DomainConfig, Settings
from sentinalops.heal.controller import HealController, TickResult
from sentinalops.heal.ledger_table import ledger_table
from sentinalops.heal.registry import ModelRegistry
from sentinalops.live.runner import _install_stop
from sentinalops.logging import get_logger
from sentinalops.serving.ledger import Ledger
from sentinalops.serving.model import ChampionModel

log = get_logger("sentinalops.heal.service")
DAY_MS = 86_400_000


class HealService:
    def __init__(self, cfg: DomainConfig, ledger: Ledger, registry: ModelRegistry, replay_days: float = 7,
                 seed: int = 0, tracker=None, drift_file: str | Path | None = None,
                 drift_report_dir: str | Path | None = None, drift_report_every_min: float = 60,
                 baseline_path: str | Path | None = None) -> None:
        self.cfg, self.ledger, self.registry = cfg, ledger, registry
        lookback = int(cfg.retrain_window_hours * 3_600_000 + replay_days * DAY_MS)
        names = cfg.feature_names
        self.controller = HealController(cfg, ledger, registry,
                                         lambda now: ledger_table(ledger, now - lookback, now, names), seed,
                                         tracker=tracker)
        self.last: TickResult | None = None
        self.drift_file = Path(drift_file) if drift_file else None
        self.last_now_ms: int | None = None
        self.tracker = tracker
        self.drift_report_dir = Path(drift_report_dir) if drift_report_dir else None
        self.drift_report_every_ms = int(drift_report_every_min * 60_000)
        self.last_drift_report: dict | None = None
        self.baseline = ChampionModel(baseline_path, names) if baseline_path else None
        self.quality: dict | None = None

    def bootstrap_if_needed(self, now_ms: int) -> str | None:
        """Register and promote ``champion.joblib`` if the registry does not know it yet."""
        path = self.registry.champion_path
        if not path.exists():
            return None
        state = self.registry.state()
        model = joblib.load(path)
        if state.champion is not None and getattr(model, "sentinal_version_", None) == state.champion:
            return None
        ap = float(getattr(model, "sentinal_holdout_ap_", math.nan))
        if math.isnan(ap):
            log.warning("champion has no holdout AP: the heal loop cannot detect degradation",
                        extra={"path": str(path)})
        reason = "bootstrap" if state.champion is None else "manual install"
        version = self.registry.register(model, {
            "holdout_ap": ap, "source": reason, "model_name": getattr(model, "sentinal_model_name_", None),
            "params": getattr(model, "sentinal_model_params_", {})}, now_ms)
        self.registry.promote(version, now_ms, reason, shadow_ms=0)
        return version

    def tick(self, now_ms: int) -> TickResult:
        self.bootstrap_if_needed(now_ms)
        self.last_now_ms = now_ms
        self.last = self.controller.tick(now_ms)
        self.update_quality(now_ms)
        self.maybe_drift_report(now_ms)
        return self.last

    def update_quality(self, now_ms: int) -> dict | None:
        """Champion and baseline scores over the metrics window. Never raises."""
        from sentinalops.heal.quality import quality

        baseline = None
        if self.baseline is not None and self.baseline.available:
            try:
                baseline, _ = self.baseline.current()
            except Exception as e:  # noqa: BLE001 - the baseline is optional
                log.warning("baseline model unavailable", extra={"error": repr(e)[:200]})
        try:
            self.quality = quality(self.ledger, now_ms, self.cfg.heal.metrics_window_minutes * 60_000,
                                   self.registry.state().champion, self.cfg.alert_policy.tiers[0].budget,
                                   baseline)
        except Exception as e:  # noqa: BLE001 - monitoring must never stop the heal loop
            log.warning("live quality failed", extra={"error": repr(e)[:300]})
        return self.quality

    def maybe_drift_report(self, now_ms: int) -> dict | None:
        """Write a drift report if the last one is older than the cadence. Never raises."""
        if self.drift_report_dir is None:
            return None
        last = self.last_drift_report
        if last is not None and now_ms - last["generated_ms"] < self.drift_report_every_ms:
            return None
        from sentinalops.monitoring import drift_report

        try:
            model, meta, version = drift_report.champion(self.registry)
            report = drift_report.run(self.ledger, self.cfg, now_ms, self.drift_report_dir, model=model,
                                      champion_meta=meta, model_version=version)
        except Exception as e:  # noqa: BLE001 - monitoring must never stop the heal loop
            log.warning("drift report failed", extra={"error": repr(e)[:300]})
            report = {"status": "failed", "generated_ms": now_ms, "error": repr(e)[:300]}
        self.last_drift_report = report
        if report.get("status") == "ok" and self.tracker is not None:
            self._track_drift(report)
        return report

    def _track_drift(self, report: dict) -> None:
        t = self.tracker
        with t.run("drift-report", tags={"kind": "drift", "champion": report.get("model_version")}):
            t.log_params({k: report.get(k) for k in ("reference_source", "reference_rows", "current_rows",
                                                     "threshold")})
            t.log_metrics({"drift_share": report["drift_share"], "drifted": float(bool(report["drifted"])),
                           "drifted_columns": len(report["drifted_columns"])})
            t.log_dict(report, "drift_summary.json")
            if report.get("html"):
                t.log_artifact(self.drift_report_dir / report["html"])

    def recent_drift(self) -> dict[str, int]:
        """Drift events per stream in the live metrics window: logged as evidence, never acted on."""
        if self.drift_file is None or self.last_now_ms is None:
            return {}
        from sentinalops.live.drift import read_drift

        since = self.last_now_ms - self.cfg.heal.metrics_window_minutes * 60_000
        counts: dict[str, int] = {}
        for e in read_drift(self.drift_file, since):
            counts[e["stream"]] = counts.get(e["stream"], 0) + 1
        return counts

    def drift_report_health(self) -> dict | None:
        r = self.last_drift_report
        return None if r is None else {k: r.get(k) for k in ("status", "drifted", "drift_share",
                                                              "drifted_columns", "generated_ms")}

    def health(self) -> dict:
        s, r = self.registry.state(), self.last
        d = r.decision if r else None
        ap = d.degradation.current.ap if d and d.degradation else None
        return {"champion": s.champion, "shadow": s.shadow, "action": r.action if r else None,
                "recent_drift": self.recent_drift(), "drift_report": self.drift_report_health(),
                "reason": d.reason if d else None, "matured": d.matured if d else None,
                "live_ap": None if ap is None or math.isnan(ap) else ap,  # strict JSON: no NaN
                "promotions": self.registry.count("promote"), "rollbacks": self.registry.count("rollback"),
                "quality": self.quality_health()}

    def quality_health(self) -> dict | None:
        q = self.quality
        if not q:
            return None

        def clean(x):
            return None if isinstance(x, float) and math.isnan(x) else x  # strict JSON: no NaN

        return {"n": q["n"], "positives": q["positives"], "base_rate": clean(q["base_rate"]),
                **{f"{m}_{k}": clean(v) for m, row in q["models"].items()
                   for k, v in row.items() if k in ("ap", "precision", "recall")}}


async def run_heal(
    cfg: DomainConfig, settings: Settings, interval_min: float, health_interval_s: float,
    metrics_port: int = 0,
) -> None:
    ledger = Ledger(Path(settings.data_dir) / "ledger.sqlite")
    from sentinalops.tracking import get_tracker

    tracker = get_tracker("sentinalops-heal", settings)
    from sentinalops.heal.mlflow_mirror import RegistryMirror

    mirror = RegistryMirror(get_tracker("sentinalops-registry", settings))
    registry = ModelRegistry(Path(settings.model_path).parent, on_event=mirror)
    if tracker.enabled:  # catch up on anything registered while MLflow was off or down
        try:
            for change in mirror.sync(registry):
                log.info("mlflow registry sync", extra={"change": change})
        except Exception as e:  # noqa: BLE001 - MLflow must never stop the heal service
            log.warning("mlflow registry sync failed", extra={"error": repr(e)[:300]})
    from sentinalops.monitoring.drift_report import disable_telemetry, report_dir

    disable_telemetry()
    service = HealService(cfg, ledger, registry, tracker=tracker,
                          drift_file=Path(settings.data_dir) / "drift.json",
                          drift_report_dir=report_dir(settings),
                          baseline_path=Path(settings.model_path).parent / "baseline.joblib")
    if metrics_port:
        from prometheus_client import CollectorRegistry

        from sentinalops.live.runner import metrics_addr
        from sentinalops.metrics import HealCollector, serve

        metrics = CollectorRegistry()
        metrics.register(HealCollector(service))
        serve(metrics, metrics_port, metrics_addr())
    stop = asyncio.Event()
    _install_stop(stop)
    log.info("heal service started", extra={"interval_min": interval_min,
                                            "registry": str(Path(settings.model_path).parent)})
    while not stop.is_set():
        try:
            await asyncio.to_thread(service.tick, int(time.time() * 1000))
        except Exception as e:  # noqa: BLE001 - a failed cycle is logged; the next one runs anyway
            log.error("heal cycle failed", extra={"error": repr(e)})
        log.info("heal health", extra=service.health())
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval_min * 60)
        except TimeoutError:
            pass
    log.info("heal service stopped", extra=service.health())
