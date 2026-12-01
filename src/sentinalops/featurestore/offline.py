"""Offline store: export the frozen feature table for Feast, build point-in-time training frames.

The hourly table (``date=YYYY-MM-DD/hour=HH.parquet``, integer ``ts_ms``) stays as it is. The
export writes one Feast-ready file per hour (UTC ``event_timestamp``, ``tick_ts_ms``, ``symbol``,
features) and skips hours whose export is newer than the source, so it is cheap to rerun.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from sentinalops.featurestore.definitions import ENTITY, EVENT_TS, FEATURE_VIEW, TICK_TS, to_feast_frame


def _target(offline_dir, src) -> object:
    return offline_dir / f"{src.parent.name.removeprefix('date=')}T{src.stem.removeprefix('hour=')}.parquet"


def export(table_dir, offline_dir, names: list[str]) -> dict:
    """Write Feast files for every table hour that is new or changed. Returns counts."""
    from pathlib import Path

    table_dir, offline_dir = Path(table_dir), Path(offline_dir)
    offline_dir.mkdir(parents=True, exist_ok=True)
    out = {"written": 0, "skipped": 0, "rows": 0}
    for src in sorted(table_dir.glob("date=*/hour=*.parquet")):
        dest = _target(offline_dir, src)
        if dest.exists() and dest.stat().st_mtime >= src.stat().st_mtime:
            out["skipped"] += 1
            continue
        df = pq.read_table(src).to_pandas()
        frame = to_feast_frame(df, names)
        tmp = dest.with_suffix(".parquet.tmp")
        frame.to_parquet(tmp, index=False)
        tmp.replace(dest)
        out["written"] += 1
        out["rows"] += len(frame)
    return out


def _tick_times(offline_dir) -> dict[str, np.ndarray]:
    """Sorted tick times per symbol across the export (two small columns only)."""
    from pathlib import Path

    files = sorted(Path(offline_dir).glob("*.parquet"))
    if not files:
        return {}
    parts = [pq.read_table(f, columns=[ENTITY, TICK_TS]).to_pandas() for f in files]
    df = pd.concat(parts, ignore_index=True)
    return {s: np.sort(g[TICK_TS].to_numpy("int64")) for s, g in df.groupby(ENTITY)}


def training_frame(store, entity_df: pd.DataFrame, offline_dir, cfg) -> pd.DataFrame:
    """Features as of each ``(symbol, ts_ms)`` row, point-in-time correct, in the input order.

    A row with no tick in the TTL before it is answered with NaN here, without asking Feast: it is
    the right answer, and Feast's Dask join raises on such rows when the source has several files.
    """
    names = cfg.feature_names
    asked = entity_df[["symbol", "ts_ms"]].reset_index(drop=True).copy()
    asked["_row"] = np.arange(len(asked))
    ticks = _tick_times(offline_dir)
    ttl = cfg.stale_ms
    covered = np.zeros(len(asked), dtype=bool)
    for sym, idx in asked.groupby("symbol").groups.items():
        times = ticks.get(sym)
        if times is None or not len(times):
            continue
        ts = asked.loc[idx, "ts_ms"].to_numpy("int64")
        pos = np.searchsorted(times, ts, side="right") - 1
        prev = np.where(pos >= 0, times[np.clip(pos, 0, None)], np.iinfo(np.int64).min)
        covered[np.asarray(idx)] = (pos >= 0) & (ts - prev <= ttl)

    result = asked.copy()
    for n in [*names, TICK_TS]:
        result[n] = np.nan
    if covered.any():
        q = asked[covered]
        ent = pd.DataFrame({ENTITY: q["symbol"].to_numpy(), "_row": q["_row"].to_numpy(),
                            EVENT_TS: pd.to_datetime(q["ts_ms"].to_numpy("int64"), unit="ms", utc=True)})
        refs = [f"{FEATURE_VIEW}:{n}" for n in [*names, TICK_TS]]
        got = store.get_historical_features(entity_df=ent, features=refs).to_df().set_index("_row")
        rows = q["_row"].to_numpy()
        for n in [*names, TICK_TS]:
            result.loc[rows, n] = got.loc[rows, n].to_numpy(float)
    result[TICK_TS] = result[TICK_TS].astype("Int64")
    return result.drop(columns="_row")


def materialize(store, start_ms: int, end_ms: int) -> None:
    """Load the newest exported vector per symbol in ``[start_ms, end_ms)`` into the online store."""
    from datetime import UTC, datetime

    start = datetime.fromtimestamp(start_ms / 1000, tz=UTC)
    store.materialize(start, datetime.fromtimestamp(end_ms / 1000, tz=UTC), feature_views=[FEATURE_VIEW])
