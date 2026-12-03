"""Load-test tooling: report parsing and verdicts, and short real runs of both benchmarks."""

import importlib.util
import json

import pytest

from sentinalops.loadtest import api as A
from sentinalops.loadtest import pipeline as P
from sentinalops.loadtest.common import percentiles


def test_percentiles_handle_empty_and_values():
    assert percentiles([])["p99"] is None and percentiles([])["n"] == 0
    p = percentiles(range(1, 101))
    assert p["p50"] == pytest.approx(50.5) and p["max"] == 100 and p["n"] == 100


def _stats_csv(prefix, rows):
    head = (
        "Type,Name,Request Count,Failure Count,Median Response Time,Average Response Time,Min Response Time,"
        "Max Response Time,Average Content Size,Requests/s,Failures/s,50%,66%,75%,80%,90%,95%,98%,99%,"
        "99.9%,99.99%,100%\n"
    )
    lines = [
        f"POST,{n},{req},{fail},10,12.5,1,{mx},100,{rps},0,10,11,12,13,14,{p95},16,{p99},20,20,{mx}"
        for n, req, fail, rps, p95, p99, mx in rows
    ]
    (prefix.parent / f"{prefix.name}_stats.csv").write_text(head + "\n".join(lines) + "\n", encoding="utf-8")


def test_parse_stats_and_verdict(tmp_path):
    _stats_csv(
        tmp_path / "u10",
        [
            ("/score", 500, 0, 50, 40, 80, 120),
            ("/score/online", 400, 0, 40, 60, 95, 130),
            ("Aggregated", 900, 0, 90, 50, 90, 130),
        ],
    )
    _stats_csv(
        tmp_path / "u20", [("/score", 500, 2, 50, 140, 180, 220), ("Aggregated", 500, 2, 50, 140, 180, 220)]
    )
    s10, s20 = A.parse_stats(tmp_path / "u10"), A.parse_stats(tmp_path / "u20")
    assert s10["/score"]["p99_ms"] == 80 and s10["/score"]["rps"] == 50
    r = {
        "target": {"p99_ms": 100, "users": 10},
        "steps": [{"users": 10, "endpoints": s10}, {"users": 20, "endpoints": s20}],
    }
    v = A.verdict(r)
    assert v["at_target_users"] == {"/score": 80, "/score/online": 95, "pass": True}
    assert v["max_users_within_target"] == 10


def test_api_runner_end_to_end_without_feast(tmp_path):
    # never import locust here: on import it monkey-patches the stdlib with gevent, and the runner's
    # subprocess and socket calls then hang in this process (the runner starts locust as a subprocess)
    if importlib.util.find_spec("locust") is None:
        pytest.skip("locust not installed (pip install -e .[loadtest])")
    report = A.run_api([2], 4, tmp_path, online=False, name="smoke")
    step = report["steps"][0]["endpoints"]
    assert step["/score"]["requests"] > 0 and step["/score"]["failures"] == 0
    assert report["warmup"]["model"] == "loaded" and report["server_errors"] == 0
    assert "| 2 | `/score` |" in (tmp_path / "smoke.md").read_text(encoding="utf-8")
    json.loads((tmp_path / "smoke.json").read_text(encoding="utf-8"))


def test_pipeline_benchmark_end_to_end(tmp_path):
    report = P.run_pipeline(tmp_path, headroom_s=150, live_s=4, name="pipe")
    assert report["processor"]["predictions"] > 0 and report["headroom"]["x_realtime"] > 1
    assert report["headroom"]["worker_errors"] == 0 and not report["headroom"]["bus_drops"]
    live = report["live"]
    assert live["predictions"] >= 2 and sum(live["late_events"].values()) == 0
    # by design a tick is published only after the 500 ms lateness allowance
    assert live["tick_to_publish_ms"]["p50"] >= 500
    assert "market event" in (tmp_path / "pipe.md").read_text(encoding="utf-8")
