"""Shared pieces for the load tests: a quick champion model, machine details, report files."""

from __future__ import annotations

import json
import os
import platform
import socket
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np


def quick_model(path: Path, seed: int = 7) -> Path:
    """Train a real champion (gbm_v1 on simulated ticks) in a few seconds; same code path as production."""
    import joblib

    from sentinalops.config import get_domain_config
    from sentinalops.simulator.regimes import make_ticks
    from sentinalops.training.train import train

    path.parent.mkdir(parents=True, exist_ok=True)
    model, _, _ = train(make_ticks("calm", 20_000, seed=seed), get_domain_config(), "gbm_v1", {})
    joblib.dump(model, path)
    return path


def machine() -> dict:
    """What the numbers were measured on (no host name: reports are committed)."""
    info = {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "processor": platform.processor() or None,
        "cpus": os.cpu_count(),
        "python": sys.version.split()[0],
    }
    try:
        import pandas
        import sklearn

        info.update(pandas=pandas.__version__, sklearn=sklearn.__version__)
    except ImportError:
        pass
    return info


def machine_line(m: dict) -> str:
    return f"{m['system']} {m['release']} {m['machine']}, {m['cpus']} logical CPUs, Python {m['python']}"


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def percentiles(values_ms, qs=(50, 95, 99)) -> dict:
    """{"p50": .., "p95": .., "p99": .., "max": .., "n": ..} in ms (None when empty)."""
    a = np.asarray(list(values_ms), dtype=float)
    if not len(a):
        return {**{f"p{q}": None for q in qs}, "max": None, "n": 0}
    return {
        **{f"p{q}": round(float(np.percentile(a, q)), 3) for q in qs},
        "max": round(float(a.max()), 3),
        "n": int(len(a)),
    }


def run_label() -> str:
    return f"{datetime.now(UTC):%Y-%m-%d}-{platform.system().lower()}-{platform.machine().lower()}"


def write_report(out_dir: Path, name: str, report: dict, markdown: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    js, md = out_dir / f"{name}.json", out_dir / f"{name}.md"
    js.write_text(json.dumps(report, indent=1, allow_nan=False), encoding="utf-8")
    md.write_text(markdown, encoding="utf-8")
    return js, md
