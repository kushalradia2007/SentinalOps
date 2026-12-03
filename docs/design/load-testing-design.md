# Load testing and latency: design

Status: built (branch `feat/load-testing`, stacked on `feat/feast-redis`). Results and how to run: `docs/perf/README.md`.

## Goal

TASKS chunk 36:
- the API under load, with a p50/p95/p99 table;
- the live pipeline's market-event-to-prediction delay;
- anything slower than 100 ms at p99 is called out.

Built as tooling that reruns on any machine (laptop now, the Oracle VM after deploy), not as a one-off.

## What the first probe runs found (and what was fixed)

The probes were Locust runs (20 users, 30 s) against the real API with a trained model, on a 16-thread Windows laptop.

1. **Cold-start race (500s).**
   - The API loaded the champion, and opened Feast, lazily inside the first requests.
   - Concurrent first requests imported scikit-learn, SciPy and PyTorch at the same moment in different threads. SciPy's `is_torch_array` found a half-imported `torch` (`partially initialized module 'torch' has no attribute 'Tensor'`), causing 14 HTTP 500s in 30 s.
   - The first `/score/online` took 16 s, and those first ~20 requests were the whole 10–20 s p99.
   - **Fix:** the API warms itself in its lifespan, before uvicorn accepts connections: champion loaded and the online store opened.
   - Warm-up never fails startup. `/health` gains `ready` and `warmup`.
2. **9 ms per ledger write.**
   - The ledger opened and closed a SQLite connection per call. Closing the last connection to a WAL database checkpoints it and removes the WAL file, every time.
   - **Fix:** one kept connection per thread, with the same commit per call. A write now takes ~0.2 ms.
3. **Up to 1.5 s waits under concurrent writes.**
   - Threads colliding inside SQLite wait in its busy handler, which backs off in coarse steps. With 8 writer threads, 6 of 4,000 writes of 0.2 ms each waited 0.5–1.5 s.
   - **Fix:** a per-process write lock queues writers in Python instead, which brought the worst case down to 115 ms. Separate processes (the API next to the live pipeline) can still meet in SQLite, which is rare.

## Decisions

- **Locust, closed loop, no think time.** Each user sends its next request as soon as the last returns, so a step measures capacity and the latency at that load.
  - The mix: `/score` (calm and stressed) 8, `/score/online` 6, `/features` 2, and `/alerts`, `/drift` and `/health` 1 each.
  - TASKS names endpoints that don't exist (`/score/BTCUSDT`, `/state`, `/predictions`); the suite uses the real ones.
- **The runner owns everything it starts.**
  - It sets up a temporary state folder with a freshly trained champion (the production training path).
  - It starts uvicorn on a free port with the Feast online store on SQLite, and a feeder thread keeps the vector fresh as the live pipeline would.
  - It waits for `ready`, runs Locust headless per step, and kills it all in `finally`.
- **The runner never imports Locust.** Locust monkey-patches the standard library with gevent on import, so the runner's own subprocess and socket calls would hang (a test hit exactly this). It runs Locust as a subprocess.
- **Pipeline benchmark: three measurements.**
  1. Processor cost, event by event.
  2. Headroom: the whole in-memory pipeline replayed flat out, reported as times real time.
  3. Live delay: real time, wall-clock `advance` at the production 1 s cadence.
     - The first 65 s of traffic are replayed instantly so the processor is warm; only later events count.
     - Tick to published prediction includes the 500 ms lateness allowance by design.
     - Event to prediction adds up to one 1 s cadence of waiting for the tick to close.
- **Traffic** is Binance-like: 10 book snapshots a second (`depth5@100ms`) plus 20 trades a second. The raw-event generator moved from the test helpers into `sentinalops.simulator.raw_events`.
- **Targets:** p99 at or under 100 ms for `/score` and `/score/online` at 10 users. Pipeline processing should be well under the 1 s tick.
  - Laptop numbers are a floor: Locust shares the CPUs.
  - The verdict that counts is from the Oracle VM after deploy.
- **CI** runs short real runs (2 users for 4 s; 150 simulated seconds and 4 live seconds) so the tooling keeps working. Full runs are manual, since timing in CI is too noisy to gate on.
