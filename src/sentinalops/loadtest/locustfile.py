"""Locust users for the SentinalOps API (run by ``python -m sentinalops.loadtest api``).

Closed-loop users with no think time: each sends its next request as soon as the last one
returns, so the run measures capacity and the latency at that load. The mix is a dashboard plus
scoring clients: mostly scoring, some reads. ``LOADTEST_ONLINE=1`` adds the Feast endpoints
(the runner keeps the online vector fresh while it runs).

By hand: ``locust -f src/sentinalops/loadtest/locustfile.py -H http://127.0.0.1:8000``
"""

from __future__ import annotations

import os
import time

from locust import HttpUser, constant

from sentinalops.simulator.regimes import example_ticks

CALM, STRESSED = example_ticks()
SYMBOL = os.environ.get("LOADTEST_SYMBOL", "BTCUSDT")
ONLINE = os.environ.get("LOADTEST_ONLINE") == "1"


def now_ms() -> int:
    return int(time.time() * 1000)


def _score(user: HttpUser, features: dict) -> None:
    user.client.post(
        "/score", json={"symbol": SYMBOL, "ts_ms": now_ms(), "features": features}, name="/score"
    )


def score_calm(user: HttpUser) -> None:
    _score(user, CALM)


def score_stressed(user: HttpUser) -> None:
    _score(user, STRESSED)


def score_online(user: HttpUser) -> None:
    user.client.post("/score/online", json={"symbol": SYMBOL}, name="/score/online")


def features(user: HttpUser) -> None:
    user.client.get(f"/features/{SYMBOL}", name="/features/{symbol}")


def alerts(user: HttpUser) -> None:
    user.client.get("/alerts", params={"since_ms": now_ms() - 3_600_000}, name="/alerts")


def drift(user: HttpUser) -> None:
    user.client.get("/drift", name="/drift")


def health(user: HttpUser) -> None:
    user.client.get("/health", name="/health")


MIX = {score_calm: 6, score_stressed: 2, alerts: 1, drift: 1, health: 1}
if ONLINE:
    MIX |= {score_online: 6, features: 2}


class ApiUser(HttpUser):
    wait_time = constant(0)
    tasks = MIX
