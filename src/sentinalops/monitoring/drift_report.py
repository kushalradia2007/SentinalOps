"""Evidently data-drift reports over the prediction ledger (docs/drift.md).

Compares a **reference** window of live feature ticks with the **current** window (the last
hour by default) and writes an HTML report for people plus a JSON summary for code:

- reference = the champion's training window when the registry recorded one (heal-promoted
  models do) and it ends before the current window starts; otherwise the trailing day before it;
- current = the last ``current_hours`` of ticks;
- columns = every model feature, plus the champion's stress probability recomputed on both
  windows when a model is given (so both sides come from the same model).

The summary says which columns drifted (Evidently picks the test per column: K-S for small
samples, normed Wasserstein for larger ones) and whether the drifted share reaches
``cfg.drift_threshold``. It is evidence for people and for the heal loop's health line. It
**never** triggers a retrain: that stays with live AP degradation (docs/healing.md).

Evidently is optional (``pip install -e .[drift]``). Without it, or with too little data, the
job reports ``unavailable`` / ``insufficient_data`` instead of failing. Evidently's anonymous
usage telemetry is switched off before it is imported.

CLI: ``python -m sentinalops.monitoring.drift_report [--current-hours 1] [--reference-hours 24]``
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sentinalops.logging import get_logger

log = get_logger("sentinalops.monitoring.drift")
HOUR_MS = 3_600_000
PREDICTION = "stress_probability"
MIN_ROWS = 200  # per window; fewer and the tests say little
MAX_REFERENCE_ROWS = 20_000  # sampled down beyond this: the report stays fast on a 2-CPU VM
KEEP_JSON = 168  # summaries kept on disk: a week at one per hour (about 10 kB each)
KEEP_HTML = 24  # full reports kept: a day (about 6 MB each)


def disable_telemetry() -> None:
    """Evidently reports anonymous usage unless told not to; we always tell it not to."""
    os.environ.setdefault("ITERATIVE_DO_NOT_TRACK", "1")
    os.environ.setdefault("DO_NOT_TRACK", "1")


def available() -> bool:
    return importlib.util.find_spec("evidently") is not None


def clean(obj):
    """Strict JSON: NaN and inf become None, NumPy scalars become Python numbers."""
    if isinstance(obj, dict):
        return {k: clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, (np.bool_, bool)):
        return bool(obj)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        return float(obj) if math.isfinite(obj) else None
    return obj


def _empty(status: str, reference: pd.DataFrame, current: pd.DataFrame, threshold: float, **extra) -> dict:
    return {"status": status, "drifted": None, "drift_share": None, "threshold": threshold,
            "drifted_columns": [], "columns": {}, "reference_rows": len(reference),
            "current_rows": len(current), **extra}


def _column_drifted(method: str, threshold: float, value: float | None) -> bool | None:
    if value is None:
        return None
    # p-value tests flag drift below the threshold; distances flag it at or above
    return value < threshold if "p_value" in method.lower() else value >= threshold


def _compare(reference: pd.DataFrame, current: pd.DataFrame, threshold: float,
             min_rows: int = MIN_ROWS) -> tuple[dict, object | None]:
    if not available():
        return _empty("unavailable", reference, current, threshold), None
    if len(reference) < min_rows or len(current) < min_rows:
        return _empty("insufficient_data", reference, current, threshold, min_rows=min_rows), None
    disable_telemetry()
    try:
        from evidently import DataDefinition, Dataset, Report
        from evidently.presets import DataDriftPreset

        columns = [c for c in reference.columns if c in current.columns]
        ref = reference[columns].astype(float)
        if len(ref) > MAX_REFERENCE_ROWS:
            ref = ref.sample(MAX_REFERENCE_ROWS, random_state=0).sort_index()
        definition = DataDefinition(numerical_columns=columns)
        with contextlib.redirect_stdout(sys.stderr):  # keep library chatter off our JSON stdout
            snapshot = Report([DataDriftPreset(drift_share=threshold)]).run(
                reference_data=Dataset.from_pandas(ref, data_definition=definition),
                current_data=Dataset.from_pandas(current[columns].astype(float), data_definition=definition))
        metrics = snapshot.dict()["metrics"]
    except Exception as e:  # noqa: BLE001 - a report must never take a service down
        log.warning("drift report failed", extra={"error": repr(e)[:300]})
        return _empty("failed", reference, current, threshold, error=repr(e)[:300]), None

    per_column: dict[str, dict] = {}
    share = None
    for m in metrics:
        config, value = m.get("config", {}), m.get("value")
        kind = str(config.get("type", ""))
        if kind.endswith("DriftedColumnsCount"):
            share = value.get("share") if isinstance(value, dict) else None
        elif kind.endswith("ValueDrift"):
            v = clean(value)
            method, cut = str(config.get("method")), float(config.get("threshold"))
            per_column[str(config.get("column"))] = {"method": method, "threshold": cut, "value": v,
                                                     "drifted": _column_drifted(method, cut, v)}
    drifted_cols = sorted(c for c, d in per_column.items() if d["drifted"])
    if share is None and per_column:
        share = len(drifted_cols) / len(per_column)
    summary = {"status": "ok", "drifted": None if share is None else bool(share >= threshold),
               "drift_share": share, "threshold": threshold, "drifted_columns": drifted_cols,
               "columns": per_column, "reference_rows": len(reference), "current_rows": len(current)}
    return clean(summary), snapshot


def compare(reference: pd.DataFrame, current: pd.DataFrame, threshold: float,
            min_rows: int = MIN_ROWS) -> dict:
    """Drift summary of ``current`` against ``reference`` (same columns, numeric)."""
    return _compare(reference, current, threshold, min_rows)[0]


def ledger_frame(ledger, since_ms: int, until_ms: int, names: list[str]) -> pd.DataFrame:
    """Feature snapshots logged in ``[since_ms, until_ms)``, one row per tick (shadow rows dropped)."""
    rows, seen = [], set()
    for r in ledger.predictions(since_ms, until_ms):
        f = r["features"]
        if not f or r["ts_ms"] in seen:
            continue
        seen.add(r["ts_ms"])
        rows.append([f.get(n, np.nan) for n in names])
    return pd.DataFrame(rows, columns=names, dtype=float)


def windows(now_ms: int, current_hours: float, reference_hours: float,
            champion_meta: dict | None) -> tuple[tuple[int, int], tuple[int, int], str]:
    """(reference, current, reference_source): both ``[start, end)`` in ms."""
    cur = (int(now_ms - current_hours * HOUR_MS), int(now_ms))
    w = (champion_meta or {}).get("window")
    if w and w[0] is not None and w[1] is not None and int(w[0]) < int(w[1]) <= cur[0]:
        return (int(w[0]), int(w[1])), cur, "champion_training"
    return (int(cur[0] - reference_hours * HOUR_MS), cur[0]), cur, "trailing"


def _with_prediction(df: pd.DataFrame, model) -> pd.DataFrame:
    if model is None or df.empty:
        return df
    try:
        cols = list(getattr(model, "feature_names_in_", df.columns))
        out = df.copy()
        out[PREDICTION] = model.predict_proba(df[cols].fillna(0.0))[:, 1]
        return out
    except Exception as e:  # noqa: BLE001 - features still get their report
        log.warning("drift report could not score with the champion", extra={"error": repr(e)[:300]})
        return df


def _prune(out_dir: Path, keep_json: int, keep_html: int) -> None:
    for pattern, keep in (("drift-*.json", keep_json), ("drift-*.html", keep_html)):
        for old in sorted(out_dir.glob(pattern))[:-keep]:
            with contextlib.suppress(OSError):
                old.unlink()


def run(ledger, cfg, now_ms: int, out_dir: str | Path, model=None, champion_meta: dict | None = None,
        model_version: str | None = None, current_hours: float = 1.0, reference_hours: float = 24.0,
        min_rows: int = MIN_ROWS, keep_json: int = KEEP_JSON,
        keep_html: int = KEEP_HTML) -> dict:
    """Build one report from the ledger; write ``drift-<now_ms>.html`` / ``.json`` under ``out_dir``."""
    ref_w, cur_w, source = windows(now_ms, current_hours, reference_hours, champion_meta)
    names = cfg.feature_names
    context = {"generated_ms": int(now_ms), "reference_window": list(ref_w), "current_window": list(cur_w),
               "reference_source": source, "model_version": model_version}
    if not available():
        empty = pd.DataFrame(columns=names)
        return {**_empty("unavailable", empty, empty, cfg.drift_threshold), **context}
    reference = _with_prediction(ledger_frame(ledger, *ref_w, names), model)
    current = _with_prediction(ledger_frame(ledger, *cur_w, names), model)
    started = time.perf_counter()
    summary, snapshot = _compare(reference, current, cfg.drift_threshold, min_rows)
    summary = {**summary, **context, "seconds": round(time.perf_counter() - started, 3)}
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"drift-{int(now_ms):013d}"
    if snapshot is not None:
        snapshot.save_html(str(stem.with_suffix(".html")))
        summary["html"] = stem.with_suffix(".html").name
    stem.with_suffix(".json").write_text(json.dumps(summary, allow_nan=False, indent=1), encoding="utf-8")
    _prune(out, keep_json, keep_html)
    log.info("drift report", extra={k: summary.get(k) for k in
                                    ("status", "drifted", "drift_share", "reference_source",
                                     "reference_rows", "current_rows", "seconds")})
    return summary


def latest(out_dir: str | Path) -> dict | None:
    """The newest JSON summary in ``out_dir`` (None when there is none)."""
    files = sorted(Path(out_dir).glob("drift-*.json"))
    for path in reversed(files):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
    return None


def report_dir(settings) -> Path:
    return Path(settings.data_dir) / "reports" / "drift"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m sentinalops.monitoring.drift_report",
                                 description="Evidently drift report over the prediction ledger.")
    ap.add_argument("--current-hours", type=float, default=1.0)
    ap.add_argument("--reference-hours", type=float, default=24.0, help="trailing reference when the "
                    "champion has no recorded training window")
    ap.add_argument("--out", type=Path, default=None, help="default: $DATA_DIR/reports/drift")
    ap.add_argument("--now-ms", type=int, default=None)
    args = ap.parse_args(argv)
    disable_telemetry()

    from sentinalops.config import Settings, get_domain_config
    from sentinalops.heal.registry import ModelRegistry
    from sentinalops.logging import configure_logging
    from sentinalops.serving.ledger import Ledger

    settings = Settings.from_env()
    configure_logging(settings.log_level)
    cfg = get_domain_config(settings.domain_config)
    ledger = Ledger(Path(settings.data_dir) / "ledger.sqlite")
    model, meta, version = champion(ModelRegistry(Path(settings.model_path).parent))
    summary = run(ledger, cfg, args.now_ms or int(time.time() * 1000), args.out or report_dir(settings),
                  model=model, champion_meta=meta, model_version=version,
                  current_hours=args.current_hours, reference_hours=args.reference_hours)
    print(json.dumps({k: v for k, v in summary.items() if k != "columns"}, indent=1))


def champion(registry) -> tuple[object | None, dict, str | None]:
    """(model, registry metadata, version) of the current champion; (None, {}, None) when unknown."""
    try:
        version = registry.state().champion
        if version is None:
            return None, {}, None
        return registry.load(version), registry.meta(version), version
    except Exception as e:  # noqa: BLE001 - the report still runs on features alone
        log.warning("drift report could not load the champion", extra={"error": repr(e)[:300]})
        return None, {}, None


if __name__ == "__main__":
    main()
