"""Load-test the HTTP API with Locust, one step per user count, and report latency per endpoint.

The runner owns everything it starts:
1. a temporary state folder with a freshly trained champion (or ``--model``);
2. the API under uvicorn on a free local port, with the Feast online store on SQLite when Feast is
   installed (a feeder thread here keeps the vector fresh, as the live pipeline would);
3. a wait until ``/health`` says ``ready`` (the API warms itself before serving);
4. Locust headless for each step; then everything is stopped, even on failure.

Locust and the API share this machine's CPUs, so absolute numbers are a floor, not a ceiling.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

from sentinalops.loadtest.common import (
    free_port,
    machine,
    machine_line,
    quick_model,
    run_label,
    write_report,
)

LOCUSTFILE = Path(__file__).with_name("locustfile.py")
KEY_ENDPOINTS = ("/score", "/score/online")


def _get(url: str, timeout: float = 2.0) -> dict:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read())


def wait_ready(base: str, timeout_s: float = 240.0, proc: subprocess.Popen | None = None) -> dict:
    """Poll ``/health`` until the API reports ``ready`` (raises if it exits or never gets there)."""
    deadline = time.time() + timeout_s
    last: dict = {}
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"API exited with code {proc.returncode} before it was ready")
        try:
            last = _get(f"{base}/health")
            if last.get("ready"):
                return last
        except OSError:
            pass
        time.sleep(0.25)
    raise TimeoutError(f"API not ready after {timeout_s:.0f} s; last /health: {last}")


class Feeder(threading.Thread):
    """Writes a fresh calm vector to the online store every ``every_s`` (what the live pipeline does)."""

    def __init__(self, env: dict, every_s: float = 0.5) -> None:
        super().__init__(daemon=True, name="feeder")
        self.env, self.every_s, self.stop = env, every_s, threading.Event()
        self.errors = 0
        self.ready = threading.Event()  # the store is open (registry created)
        self.failure: Exception | None = None

    def run(self) -> None:
        from sentinalops.config import Settings, get_domain_config
        from sentinalops.featurestore.store import OnlineFeatures, open_store
        from sentinalops.simulator.regimes import example_ticks

        settings = Settings.from_env(self.env)
        cfg = get_domain_config(settings.domain_config)
        try:
            online = OnlineFeatures(open_store(settings, cfg), cfg)
        except Exception as e:  # noqa: BLE001 - reported by the runner
            self.failure = e
            return
        finally:
            self.ready.set()
        calm, _ = example_ticks()
        while not self.stop.is_set():
            try:
                online.write([{"symbol": cfg.symbol, "ts_ms": int(time.time() * 1000), "features": calm}])
            except Exception:  # noqa: BLE001 - counted; the API then reports stale features
                self.errors += 1
            self.stop.wait(self.every_s)


def _num(row: dict, key: str) -> float | None:
    v = row.get(key)
    return None if v in (None, "", "N/A") else float(v)


def parse_stats(prefix: Path) -> dict:
    """Locust's ``<prefix>_stats.csv`` and ``_failures.csv`` -> per-endpoint numbers."""
    out: dict = {}
    for r in csv.DictReader(open(f"{prefix}_stats.csv", encoding="utf-8")):
        out[r["Name"]] = {
            "requests": int(r["Request Count"]),
            "failures": int(r["Failure Count"]),
            "rps": round(_num(r, "Requests/s") or 0.0, 2),
            "avg_ms": round(_num(r, "Average Response Time") or 0.0, 1),
            "p50_ms": _num(r, "50%"),
            "p95_ms": _num(r, "95%"),
            "p99_ms": _num(r, "99%"),
            "max_ms": _num(r, "100%"),
        }
    fails = Path(f"{prefix}_failures.csv")
    if fails.exists():
        out["_failures"] = [
            {"endpoint": f["Name"], "error": f["Error"][:200], "count": int(f["Occurrences"])}
            for f in csv.DictReader(open(fails, encoding="utf-8"))
        ]
    return out


def run_api(
    steps: list[int],
    seconds: int,
    out_dir: Path,
    model: Path | None = None,
    online: bool = True,
    target_p99_ms: float = 100.0,
    target_users: int = 10,
    name: str | None = None,
) -> dict:
    from sentinalops.config import Settings
    from sentinalops.featurestore.store import available as feast_available

    work = Path(tempfile.mkdtemp(prefix="sentinalops-loadtest-"))
    model = model or quick_model(work / "models" / "champion.joblib")
    online = online and feast_available()
    domain = Path(Settings().domain_config).resolve()
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    env = {
        **os.environ,
        "MODEL_PATH": str(model),
        "DATA_DIR": str(work / "data"),
        "DOMAIN_CONFIG": str(domain),
        "LOG_LEVEL": "WARNING",
        "FEAST_ONLINE": "sqlite" if online else "",
        "LOADTEST_ONLINE": "1" if online else "0",
    }
    server = feeder = None
    results: dict = {"steps": []}
    try:
        if online:  # the feeder opens the store first (registry created), then keeps the vector fresh
            feeder = Feeder(env)
            feeder.start()
            feeder.ready.wait(timeout=180)
            if feeder.failure is not None:
                raise RuntimeError(f"feature store feeder failed: {feeder.failure!r}")
        t0 = time.perf_counter()
        server = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "--factory",
                "sentinalops.serving.app:create_app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--log-level",
                "warning",
            ],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=open(work / "api.err", "w"),
        )
        health = wait_ready(base, proc=server)
        results["startup_s"] = round(time.perf_counter() - t0, 2)
        results["warmup"] = health.get("warmup")
        for users in steps:
            prefix = work / f"u{users}"
            cmd = [
                sys.executable,
                "-m",
                "locust",
                "-f",
                str(LOCUSTFILE),
                "--headless",
                "-u",
                str(users),
                "-r",
                str(users),
                "-t",
                f"{seconds}s",
                "-H",
                base,
                "--only-summary",
                "--csv",
                str(prefix),
                "--stop-timeout",
                "5",
            ]
            subprocess.run(cmd, env=env, capture_output=True, timeout=seconds + 120)
            stats = parse_stats(prefix)
            results["steps"].append({"users": users, "seconds": seconds, "endpoints": stats})
            agg = stats.get("Aggregated", {})
            print(
                f"{users:>3} users: {agg.get('rps')} req/s  p50 {agg.get('p50_ms')}"
                f"  p99 {agg.get('p99_ms')} ms"
                f"  failures {agg.get('failures')}",
                flush=True,
            )
    finally:
        if server is not None:
            server.kill()
            server.wait(timeout=10)
        if feeder is not None:
            feeder.stop.set()
    errors = (
        (work / "api.err").read_text(encoding="utf-8", errors="replace")
        if (work / "api.err").exists()
        else ""
    )
    results.update(
        machine=machine(),
        online=online,
        target={"p99_ms": target_p99_ms, "users": target_users},
        server_errors=sum("Traceback" in line for line in errors.splitlines()),
        feeder_errors=feeder.errors if feeder else 0,
    )
    results["verdict"] = verdict(results)
    name = name or f"api-{run_label()}"
    js, md = write_report(out_dir, name, results, render(results))
    print(f"report: {md}")
    return results


def verdict(results: dict) -> dict:
    """Target check at ``target.users``, and the most users with every key endpoint inside the target."""
    target, users = results["target"]["p99_ms"], results["target"]["users"]
    ok_steps = []
    at_target = None
    for step in results["steps"]:
        eps = step["endpoints"]
        keys = [k for k in KEY_ENDPOINTS if k in eps]
        fine = all((eps[k]["p99_ms"] or 1e9) <= target and eps[k]["failures"] == 0 for k in keys)
        if fine:
            ok_steps.append(step["users"])
        if step["users"] == users:
            at_target = {k: eps[k]["p99_ms"] for k in keys} | {"pass": fine}
    return {"at_target_users": at_target, "max_users_within_target": max(ok_steps) if ok_steps else None}


def render(r: dict) -> str:
    m = r["machine"]
    lines = [
        f"# API load test ({run_label()})",
        "",
        f"Machine: {machine_line(m)}. "
        f"Locust and the API share these CPUs.",
        "",
        f"Startup to ready: {r.get('startup_s')} s (warm-up: {r.get('warmup')}). "
        f"Online endpoints: {'on (Feast, SQLite store)' if r['online'] else 'off'}.",
        "",
        "| Users | Endpoint | Requests | Failures | req/s | p50 ms | p95 ms | p99 ms | max ms |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for step in r["steps"]:
        for name, e in step["endpoints"].items():
            if name.startswith("_"):
                continue
            label = f"**{name}**" if name == "Aggregated" else f"`{name}`"
            lines.append(
                f"| {step['users']} | {label} | {e['requests']} | {e['failures']} | {e['rps']} | "
                f"{e['p50_ms']} | {e['p95_ms']} | {e['p99_ms']} | {e['max_ms']} |"
            )
    v, t = r["verdict"], r["target"]
    lines += [
        "",
        f"Target: p99 <= {t['p99_ms']} ms for {', '.join(KEY_ENDPOINTS)} at {t['users']} users: "
        f"{v['at_target_users']}. Most users within target: {v['max_users_within_target']}.",
        f"Server tracebacks: {r['server_errors']}. Feeder errors: {r['feeder_errors']}.",
    ]
    fails = [f for s in r["steps"] for f in s["endpoints"].get("_failures", [])]
    if fails:
        lines += ["", "Failures:"] + [f"- `{f['endpoint']}` x{f['count']}: {f['error']}" for f in fails]
    return "\n".join(lines) + "\n"
