# Performance: API load and pipeline latency

Design: `docs/design/load-testing-design.md`. Code: `src/sentinalops/loadtest/`.

```
pip install -e .[loadtest]
python -m sentinalops.loadtest api        # Locust: 1, 10, 20, 50 users, 30 s each (--users, --seconds)
python -m sentinalops.loadtest pipeline   # processor cost, headroom, market-event-to-prediction delay
```

Each run trains a fresh champion, starts what it needs on a temporary folder, stops it all, and writes `<kind>-<date>-<os>-<arch>.json` and `.md` here.

## Results so far

The first numbers are from a Windows laptop: 16 logical CPUs, Python 3.11, with Locust on the same CPUs as the API. Treat them as a floor. The numbers that decide the targets come from the Oracle VM after deploy, by running the same commands there.

### API

Full table: `api-2026-12-03-windows-amd64.md`.

| Users | req/s | `/score` p50 / p99 ms | `/score/online` p50 / p99 ms | Failures |
|---|---|---|---|---|
| 1 | 106 | 9 / 14 | 11 / 30 | 0 |
| 10 | 117 | 81 / 120 | 120 / 180 | 0 |
| 20 | 113 | 160 / 380 | 230 / 1100 | 0 |
| 50 | 116 | 400 / 1300 | 490 / 1500 | 0 |

- **One worker serves about 115 req/s** whatever the number of users. After that, extra users only queue. At 10 closed-loop users, Little's law already gives an ~86 ms average, so p99 lands at 120 ms (`/score`) and 180 ms (`/score/online`).
- **Startup:** about 21 s to ready, almost all of it opening Feast (17 s of warm-up). It now happens before the first request instead of inside it.

### Pipeline

Full table: `pipeline-2026-12-03-windows-amd64.md`. Traffic is 10 book snapshots a second plus 20 trades a second.

| Measure | p50 ms | p99 ms |
|---|---|---|
| One event, no tick | 0.003 | 0.015 |
| Event that closes a tick (34 features + champion score) | 18.7 | 23.7 |
| Tick time → prediction published (includes the 500 ms lateness allowance) | 560 | 668 |
| Market event → its prediction published | 1062 | 1560 |

- **Headroom:** the whole pipeline (bus, features, outcomes, ledger, alerts) runs at 43.5× real time with no bus drops, no worker errors and no late events.
- **Where the delay comes from:** almost all of it is by design, not processing. That's the 500 ms wait for late events, plus up to 1 s for an event's tick to close. Processing adds about 20–60 ms.

## Fixed along the way

All three were found by the first probe runs: 20 users for 30 s against the code as it was.

| Before | After | Cause and fix |
|---|---|---|
| 14 HTTP 500s per 30 s; p99 10–20 s | 0 failures; p99 0.5–0.9 s (same 20 users) | The model loaded and Feast opened inside the first concurrent requests, which raced on first imports (`partially initialized module 'torch'`). The API now warms itself before serving; `/health` reports `ready`. |
| 9 ms per ledger write | 0.2 ms | A SQLite connection per call: closing the last one checkpoints the WAL every time. Now one kept connection per thread, with the same commit per call. |
| Up to 1.5 s for a 0.2 ms write under 8 threads | 115 ms worst case | Threads collided inside SQLite's busy handler, which backs off in coarse steps. Writers now queue on a per-process lock. |

## Over target (p99 above 100 ms)

TASKS 36.6 says to open an issue for each of these. Not opened yet: they're listed here first.

1. **`/score` and `/score/online` at 10 users:** 120 ms and 180 ms on this laptop.
   - The cause is capacity (one worker process at about 115 req/s), not a slow step: a single request takes 9–11 ms.
   - Options: run uvicorn with `--workers N`, or make scoring async with a batched ledger writer.
   - Re-measure on the Oracle VM first. The deploy kit doesn't run the API at all yet (only the live pipeline and the heal loop), so there's no production target to miss today.
2. **A ~1 s outlier, once or twice per step** (only in `max`, and in the p99 of the rarest endpoints at 20 users). It's not the ledger: writes alone max out at 33 ms single-threaded. Unexplained on a laptop shared with Locust; check whether it shows up on the VM.

The pipeline is far inside its budget: 19 ms of processing per 1 s tick.
