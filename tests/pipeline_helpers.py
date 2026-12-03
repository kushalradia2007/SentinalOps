"""Synthetic recordings in the recorder's on-disk layout, for pipeline tests and the speed check."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from sentinalops.data.recorder.messages import AGG_TRADE, DEPTH5
from sentinalops.data.recorder.sink import ParquetSink
from sentinalops.simulator.raw_events import H0, make_events  # noqa: F401 - re-exported for tests


def write_recording(root: Path, depth: pd.DataFrame, trades: pd.DataFrame, chunk_s: int = 600) -> None:
    """Write through the real ``ParquetSink``, several files per hour like a live recorder."""
    sink = ParquetSink(root)
    for kind, df in ((DEPTH5, depth), (AGG_TRADE, trades)):
        if len(df) == 0:
            continue
        bucket = df["recv_time_ms"] // (chunk_s * 1000)
        for _, part in df.groupby(bucket, sort=True):
            for row in part.to_dict("records"):
                sink.add(kind, row)
            res = sink.flush()
            assert not res.errors, res.errors
