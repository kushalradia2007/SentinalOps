"""MLflow tracking that can never break the system it observes.

``Tracker`` is a thin, fail-safe wrapper over MLflow:

- **Off by default.** An empty ``MLFLOW_TRACKING_URI`` (or MLflow not installed) makes every call a
  no-op that returns ``None``.
- **Never raises.** Any MLflow error is logged as a warning. After a failure the tracker stays quiet
  for ``cooldown_s`` instead of retrying (and waiting) on every call, so a heal cycle can't stall on
  a dead tracking server. HTTP retries and timeouts are capped for the same reason.
- **Models** are logged as an MLflow pyfunc wrapping the joblib file (``mlflow_pyfunc.py``), with
  explicit requirements, so logging is fast and works for every model package.
"""

from __future__ import annotations

import contextlib
import io
import math
import os
import tempfile
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import joblib

from sentinalops.logging import get_logger

log = get_logger("sentinalops.tracking")


class Tracker:
    def __init__(self, uri: str | None, experiment: str, timeout_s: float = 10.0,
                 cooldown_s: float = 60.0) -> None:
        self.uri, self.experiment = (uri or "").strip(), experiment
        self.cooldown_s = cooldown_s
        self._down_until = 0.0
        self._mlflow = None
        if self.uri:
            try:
                import mlflow
            except ImportError:
                log.warning("MLFLOW_TRACKING_URI is set but mlflow is not installed; tracking is off")
            else:
                self._mlflow = mlflow
                if self.uri.startswith("http"):
                    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "0")
                    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", str(int(timeout_s)))

    @property
    def enabled(self) -> bool:
        return self._mlflow is not None

    def _ready(self) -> bool:
        return self.enabled and time.monotonic() >= self._down_until

    def _fail(self, what: str, e: Exception) -> None:
        self._down_until = time.monotonic() + self.cooldown_s
        log.warning("mlflow call failed; tracking paused", extra={"call": what, "error": repr(e)[:300],
                                                                 "pause_s": self.cooldown_s})

    def _call(self, what: str, fn, *args, **kwargs):
        if not self._ready() or self._mlflow.active_run() is None:
            return None
        try:
            return fn(*args, **kwargs)
        except Exception as e:  # noqa: BLE001 - tracking must never break the caller
            self._fail(what, e)
            return None

    @contextlib.contextmanager
    def run(self, name: str, tags: dict | None = None, nested: bool = False) -> Iterator[str | None]:
        """A run as a context manager; yields its id, or ``None`` when tracking is off or failing."""
        if not self._ready():
            yield None
            return
        mlf = self._mlflow
        try:
            mlf.set_tracking_uri(self.uri)
            if not nested:
                mlf.set_experiment(self.experiment)
            active = mlf.start_run(run_name=name, nested=nested, tags=tags or {})
        except Exception as e:  # noqa: BLE001
            self._fail("start_run", e)
            yield None
            return
        status = "FINISHED"
        try:
            yield active.info.run_id
        except BaseException:
            status = "FAILED"
            raise
        finally:
            try:
                # MLflow prints a run link (with an emoji) to the console; a non-UTF-8 console
                # (Windows cp1252) cannot encode it, so capture that output instead.
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    mlf.end_run(status=status)
            except Exception as e:  # noqa: BLE001
                self._fail("end_run", e)

    def log_params(self, params: dict) -> None:
        clean = {k: str(v)[:500] for k, v in params.items()}
        return self._call("log_params", self._mlflow.log_params, clean) if self.enabled else None

    def log_metrics(self, metrics: dict, step: int | None = None) -> None:
        clean = {k: float(v) for k, v in metrics.items()
                 if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v))}
        if not clean or not self.enabled:
            return None
        return self._call("log_metrics", self._mlflow.log_metrics, clean, step=step)

    def set_tags(self, tags: dict) -> None:
        return self._call("set_tags", self._mlflow.set_tags, {k: str(v) for k, v in tags.items()}) \
            if self.enabled else None

    def log_dict(self, obj: dict, name: str) -> None:
        return self._call("log_dict", self._mlflow.log_dict, obj, name) if self.enabled else None

    def log_text(self, text: str, name: str) -> None:
        return self._call("log_text", self._mlflow.log_text, text, name) if self.enabled else None

    def log_artifact(self, path: str | Path) -> None:
        return self._call("log_artifact", self._mlflow.log_artifact, str(path)) if self.enabled else None

    def log_model(self, model: Any, name: str = "model", tags: dict | None = None) -> str | None:
        """Log a fitted model as a pyfunc; returns its model URI (or ``None``)."""
        if not self.enabled:
            return None

        def _log() -> str:
            from sentinalops.mlflow_pyfunc import SentinalPyfunc

            with tempfile.TemporaryDirectory() as d:
                path = Path(d) / "model.joblib"
                joblib.dump(model, path)
                info = self._mlflow.pyfunc.log_model(
                    name=name, python_model=SentinalPyfunc(), artifacts={"model": str(path)},
                    pip_requirements=["sentinalops"])
            if tags:
                self._mlflow.set_tags({f"model.{k}": str(v)[:500] for k, v in tags.items()})
            return info.model_uri

        return self._call("log_model", _log)


def get_tracker(experiment: str, settings=None) -> Tracker:
    """Tracker for ``experiment`` from ``MLFLOW_TRACKING_URI`` (off when unset)."""
    from sentinalops.config import Settings

    settings = settings or Settings.from_env()
    return Tracker(settings.mlflow_tracking_uri, experiment)
