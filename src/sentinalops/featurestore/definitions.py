"""Feast objects generated from the domain config, so the store can never disagree with the model inputs.

- entity ``symbol``;
- feature view ``liquidity_features``: every model feature (``Float64``) plus ``tick_ts_ms``
  (``Int64``, not a model input). Feast keeps online timestamps to the second only; the exact
  tick time is what staleness checks and ledger joins need.

The view's TTL is ``cfg.stale_data_seconds``: a point-in-time lookup never carries a tick across
a feed gap longer than the live pipeline itself tolerates.
"""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pandas as pd

FEATURE_VIEW = "liquidity_features"
ENTITY = "symbol"
TICK_TS = "tick_ts_ms"
EVENT_TS = "event_timestamp"
PROJECT = "sentinalops"


def definitions(cfg, offline_dir: str | Path):
    """(entity, feature view) for ``cfg``; the offline source is the export directory."""
    from feast import Entity, FeatureView, Field, FileSource, ValueType
    from feast.types import Float64, Int64

    entity = Entity(name=ENTITY, join_keys=[ENTITY], value_type=ValueType.STRING,
                    description="trading pair, e.g. BTCUSDT")
    source = FileSource(name=f"{FEATURE_VIEW}_offline", path=str(Path(offline_dir).resolve()),
                        timestamp_field=EVENT_TS)
    view = FeatureView(
        name=FEATURE_VIEW, entities=[entity], ttl=timedelta(seconds=cfg.stale_data_seconds),
        schema=[*(Field(name=n, dtype=Float64) for n in cfg.feature_names), Field(name=TICK_TS, dtype=Int64)],
        source=source, online=True,
        description="order-book and trade microstructure features, one row per second",
    )
    return entity, view


def to_feast_frame(df: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Rows with ``symbol``, ``ts_ms`` and the features -> Feast's layout (UTC-aware event time)."""
    out = pd.DataFrame({
        ENTITY: df["symbol"].astype(str).to_numpy(),
        EVENT_TS: pd.to_datetime(df["ts_ms"].to_numpy("int64"), unit="ms", utc=True),
        TICK_TS: df["ts_ms"].to_numpy("int64"),
    })
    for n in names:
        out[n] = df[n].to_numpy(float) if n in df else float("nan")
    return out
