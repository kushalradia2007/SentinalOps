"""FastAPI inference service: /score, /score/online, /features, /outcomes, /alerts, /explain, /drift,
/metrics, /health.

``POST /score`` takes one feature tick and returns the probability that liquidity stress
starts within the horizon. Each prediction is stored in the prediction ledger
(``data_dir/ledger.sqlite``, chunk 34). ``POST /outcomes`` stores the verified outcome of an
earlier tick there too.
"""

from __future__ import annotations

import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from prometheus_client import CollectorRegistry, Counter, Histogram, make_asgi_app
from pydantic import BaseModel

from sentinalops.config import Settings, get_domain_config
from sentinalops.logging import configure_logging, get_logger
from sentinalops.schemas import OutcomeLabel, ScoreRequest, StressPrediction
from sentinalops.serving.ledger import Ledger
from sentinalops.serving.model import ChampionModel, ModelUnavailable


class OnlineScoreRequest(BaseModel):
    symbol: str


def create_app(settings: Settings | None = None, now_ms: Callable[[], int] | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    now_ms = now_ms or (lambda: int(time.time() * 1000))
    configure_logging(settings.log_level)
    log = get_logger("sentinalops.api")
    cfg = get_domain_config(settings.domain_config)
    threshold = settings.effective_threshold(cfg)
    feature_order = cfg.feature_names
    expected = set(feature_order)

    registry = CollectorRegistry()
    prob_h = Histogram("sentinalops_stress_probability", "Forecast stress probability",
                       buckets=[i / 10 for i in range(11)], registry=registry)
    alerts_c = Counter("sentinalops_alerts_total", "Ticks scored at or above the alert threshold",
                       registry=registry)
    outcomes_c = Counter("sentinalops_outcomes_total", "Verified outcomes received", ["label"],
                         registry=registry)

    warmup: dict = {}

    def warm() -> None:
        """Load the champion (and open the online store) before the first request.

        Lazily, the first requests did it concurrently in the thread pool: they raced on first
        imports (scikit-learn, SciPy, PyTorch: ``partially initialized module 'torch'``, HTTP 500)
        and waited up to ~16 s each. Never fails startup: a missing model or store is reported in
        ``/health`` and the endpoints answer 503 as before.
        """
        started = time.perf_counter()
        try:
            champion.current()
            warmup["model"] = "loaded"
        except ModelUnavailable as e:
            warmup["model"] = f"unavailable: {e}"
        except Exception as e:  # noqa: BLE001 - a broken file is reported, not fatal
            warmup["model"] = f"failed: {e!r}"[:300]
        if settings.feast_online:
            try:
                online_features()
                warmup["feature_store"] = "open"
            except HTTPException as e:
                warmup["feature_store"] = f"unavailable: {e.detail}"
            except Exception as e:  # noqa: BLE001
                warmup["feature_store"] = f"failed: {e!r}"[:300]
        warmup["seconds"] = round(time.perf_counter() - started, 3)
        log.info("api warm", extra=warmup)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        warm()  # before uvicorn accepts connections
        yield

    app = FastAPI(title="SentinalOps", version="0.2.0", lifespan=lifespan)
    app.mount("/metrics", make_asgi_app(registry=registry))

    # Request metrics (37.1), labelled by route template (/features/{symbol}), never the raw path,
    # so a client cannot create unbounded series. /metrics itself is not counted.
    requests_c = Counter("sentinalops_http_requests", "API requests, by method, route and status",
                         ["method", "route", "status"], registry=registry)
    latency_h = Histogram("sentinalops_http_request_duration_seconds",
                          "API request latency, by method and route",
                          ["method", "route"], registry=registry,
                          buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0))

    @app.middleware("http")
    async def request_metrics(request: Request, call_next):
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            route = request.scope.get("route")
            template = getattr(route, "path", None)
            if template is not None and not request.url.path.startswith("/metrics"):
                requests_c.labels(request.method, template, str(status)).inc()
                latency_h.labels(request.method, template).observe(time.perf_counter() - started)

    champion = ChampionModel(settings.model_path, feature_order)

    ledger = Ledger(settings.data_dir / "ledger.sqlite")

    @app.post("/score", response_model=StressPrediction)
    def score(req: ScoreRequest) -> StressPrediction:
        if req.symbol != cfg.symbol:
            raise HTTPException(status_code=422, detail=f"this service scores {cfg.symbol} only")
        missing, extra = sorted(expected - req.features.keys()), sorted(req.features.keys() - expected)
        if missing or extra:
            raise HTTPException(status_code=422, detail={"missing": missing, "unexpected": extra})
        try:
            p, version = champion.predict(req.features)
        except ModelUnavailable as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        pred = StressPrediction(symbol=req.symbol, ts_ms=req.ts_ms, horizon_s=cfg.label_horizon_seconds,
                                probability=p, alert=p >= threshold, threshold=threshold,
                                model_version=version)
        prob_h.observe(p)
        if pred.alert:
            alerts_c.inc()
        ledger.add_prediction(pred, req.features)
        log.info("scored", extra={"ts_ms": req.ts_ms, "probability": round(p, 4), "alert": pred.alert})
        return pred

    online_state: dict = {"store": None}
    online_lock = threading.Lock()

    def online_features():
        """The online feature store, opened on first use (startup and /score never touch Feast)."""
        from sentinalops.featurestore.store import FeatureStoreUnavailable, OnlineFeatures, open_store

        with online_lock:
            if online_state["store"] is None:
                try:
                    online_state["store"] = OnlineFeatures(open_store(settings, cfg), cfg)
                except FeatureStoreUnavailable as e:
                    raise HTTPException(status_code=503, detail=str(e)) from e
            return online_state["store"]

    def latest_vector(symbol: str) -> tuple[dict, int]:
        online = online_features()
        try:
            got = online.read(symbol)
        except Exception as e:  # noqa: BLE001 - Redis down or similar: a clean 503, never a crash
            log.warning("online feature store read failed", extra={"error": repr(e)[:200]})
            detail = f"online feature store unreachable: {e!r}"[:300]
            raise HTTPException(status_code=503, detail=detail) from e
        if got is None:
            raise HTTPException(status_code=404, detail=f"no online features for {symbol}")
        return got

    @app.get("/features/{symbol}")
    def online_vector(symbol: str) -> dict:
        """The latest feature vector the live stream wrote for ``symbol``, and its age."""
        features, ts = latest_vector(symbol)
        return {"symbol": symbol, "ts_ms": ts, "feature_age_ms": now_ms() - ts, "features": features}

    @app.post("/score/online")
    def score_online(req: OnlineScoreRequest) -> dict:
        """Score the latest online vector (POST: it writes the ledger and the counters).

        The prediction is stamped with the tick's own ``ts_ms`` and a stable id, so it joins the
        verified outcome and repeat calls within one tick are one ledger row.
        """
        from sentinalops.featurestore.store import max_age_ms
        from sentinalops.live.bus import stable_prediction_id

        if req.symbol != cfg.symbol:
            raise HTTPException(status_code=422, detail=f"this service scores {cfg.symbol} only")
        features, ts = latest_vector(req.symbol)
        age = now_ms() - ts
        if age > max_age_ms(cfg):
            limit = max_age_ms(cfg)
            detail = f"online features are stale ({age} ms old, limit {limit} ms): is the pipeline up?"
            raise HTTPException(status_code=503, detail=detail)
        try:
            p, version = champion.predict(features)
        except ModelUnavailable as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        pred = StressPrediction(prediction_id=stable_prediction_id(req.symbol, ts, version),
                                symbol=req.symbol, ts_ms=ts, horizon_s=cfg.label_horizon_seconds,
                                probability=p, alert=p >= threshold, threshold=threshold,
                                model_version=version)
        if ledger.add_prediction(pred, features):
            prob_h.observe(p)
            if pred.alert:
                alerts_c.inc()
        return {**pred.model_dump(mode="json"), "feature_age_ms": age}

    @app.post("/outcomes")
    def outcomes(outcome: OutcomeLabel) -> dict:
        label = "void" if outcome.label is None else str(outcome.label)
        outcomes_c.labels(label).inc()
        ledger.add_outcome(outcome)
        log.info("outcome recorded", extra={"ts_ms": outcome.ts_ms, "label": label})
        return {"status": "recorded", "ts_ms": outcome.ts_ms, "label": outcome.label}

    @app.get("/alerts")
    def alerts(since_ms: int = 0, until_ms: int | None = None) -> dict:
        """Alert episodes (open, escalate, close folded together) with their verified outcome."""
        return {"episodes": ledger.alert_episodes(since_ms, until_ms)}

    @app.post("/explain")
    def explain_tick(req: ScoreRequest) -> dict:
        """The champion's stress probability for one tick, and its top drivers (SHAP)."""
        from sentinalops.explain import explain

        if req.symbol != cfg.symbol:
            raise HTTPException(status_code=422, detail=f"this service scores {cfg.symbol} only")
        missing = sorted(expected - req.features.keys())
        if missing:
            raise HTTPException(status_code=422, detail={"missing": missing})
        try:
            model, version = champion.current()
            p, _ = champion.predict(req.features)
        except ModelUnavailable as e:
            raise HTTPException(status_code=503, detail=str(e)) from e
        recent = [r["features"] for r in ledger.predictions(max(0, req.ts_ms - 3_600_000), req.ts_ms + 1)
                  if r["features"]][-cfg.alert_policy.explain_background:]
        e = explain(model, req.features, recent, cfg.alert_policy.explain_top_k)
        return {"probability": p, "model_version": version, **e.to_dict()}

    @app.get("/drift")
    def drift() -> dict:
        """The newest Evidently drift summary written by the heal service (docs/drift.md)."""
        from sentinalops.monitoring.drift_report import latest, report_dir

        summary = latest(report_dir(settings))
        return summary if summary is not None else {"status": "none"}

    @app.get("/health")
    def health() -> dict:
        ready = warmup.get("model") == "loaded" and warmup.get("feature_store", "open") == "open"
        return {"status": "ok", "ready": ready, "warmup": dict(warmup),
                "model_loaded": settings.model_path.exists(), "domain": cfg.domain,
                "symbol": cfg.symbol, "horizon_s": cfg.label_horizon_seconds,
                "alert_threshold": threshold, "ts": time.time()}

    return app
