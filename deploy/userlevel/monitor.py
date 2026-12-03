"""The Oracle monitor screen for the user-level deploy: process state from PID files, logs from files.

    deploy/userlevel/status.sh          one snapshot
    deploy/userlevel/status.sh live     refresh every 10 s
"""

from __future__ import annotations

import importlib.util
import json
import os
import urllib.request
from collections import deque
from pathlib import Path

HERE = Path(__file__).resolve().parent
BASE = Path(os.environ.get("SENTINALOPS_HOME") or HERE.parents[2])
NAMES = ("mlflow", "live", "heal", "api", "prometheus", "grafana")
UNIT_TO_NAME = {"sentinalops-live": "live", "sentinalops-heal": "heal"}


def _oracle_monitor():
    spec = importlib.util.spec_from_file_location("oracle_monitor", HERE.parent / "oracle" / "monitor.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def log_tail(base: Path, name: str, lines: int = 400) -> str:
    path = base / "logs" / f"{name}.log"
    try:
        with path.open(encoding="utf-8", errors="replace") as f:
            return "".join(deque(f, maxlen=lines))
    except OSError:
        return ""


def process_state(base: Path, name: str) -> str:
    pidfile = base / "run" / f"{name}.pid"
    try:
        pid = int(pidfile.read_text().strip())
    except (OSError, ValueError):
        return "stopped" if (base / "STOP").exists() else "not running"
    try:
        os.kill(pid, 0)
    except OSError:
        return f"dead (stale pid {pid})"
    return f"running (pid {pid})"


def api_health(port: int) -> str:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3) as r:
            h = json.loads(r.read())
    except (OSError, ValueError) as e:
        return f"unreachable ({type(e).__name__})"
    return f"ready={h.get('ready')} warmup={h.get('warmup')}"


def render(base: Path = BASE, port: int | None = None) -> str:
    mon = _oracle_monitor()
    port = port or int(os.environ.get("API_PORT") or 8000)
    text = mon.render(
        data_dir=base / "state" / "data",
        models_dir=base / "state" / "models",
        journal=lambda unit: log_tail(base, UNIT_TO_NAME.get(unit, unit)),
        state=lambda name: process_state(base, name),
        units=NAMES,
    )
    return text + f"\n\n== API\nhealth      : {api_health(port)}"


if __name__ == "__main__":
    print(render())
