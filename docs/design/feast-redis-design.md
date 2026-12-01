# Feast feature store + Redis online store: design

Status: approved with five review adjustments (folded in below). Branch `feat/feast-redis`. User-facing doc: `docs/feature-store.md`.

## Goal

Serve and train from one feature definition:
- a Redis online store holding the latest feature vector per symbol, written by the live stream and read by the API;
- a Parquet offline store giving point-in-time-correct training frames.

The frozen hourly feature table and the scoring path are unchanged. Feast is optional; with it off, nothing else changes.

## Probes (Feast 0.68, pandas 2.3.3, Windows and Linux)

- `feast[redis]` resolves with every extra. `pip check` is clean. It moves `prometheus_client` to 0.24 and `tenacity` to 8.5.
- Point-in-time join: equal to our table, row for row. An entity time between ticks gets the earlier tick.
- Online: reads take about 1 ms. SQLite writes take about 8 ms (Redis is faster), so writes stay off the scoring path.
- Feast's Redis store code runs against `fakeredis`, so tests cover the Redis path with no server.
- Online timestamps come back to the second only (`<feature>__ts`), so the exact tick time is stored as a field.
- Directory sources: when a query falls more than the TTL after the last tick (a feed gap), Feast's Dask join raises `NotImplementedError` (nulls in the index). Single-file sources return NA. See decision 7.
- Feast 0.68 has no usage telemetry left. `FEAST_USAGE=False` is still set, for older versions in the allowed range.

## Decisions

1. **Definitions are generated from the domain config.**
   - Entity `symbol`.
   - Feature view `liquidity_features`: the 34 model features as `Float64`, plus `tick_ts_ms` (`Int64`), which is not a model input.
   - The store can never disagree with `cfg.feature_names`.
   - The repo config is built in code from settings (no YAML to drift); the registry is `$DATA_DIR/feast/registry.db`.
   - `open_store()` runs an idempotent `apply()`, so the live writer and the API can start in either order on a fresh VM.
2. **The tick time is a field** (review 1). `tick_ts_ms` gives exact staleness, because online timestamps are second precision.
   - `/score/online` records its prediction at that `ts_ms`, so it joins with the verifier's outcome on `(symbol, ts_ms, horizon_s)`.
   - It uses `stable_prediction_id(symbol, tick_ts_ms, version)`, so repeat calls within one tick are one ledger row.
3. **Staleness = `cfg.stale_data_seconds` (3 s)** (review 2).
   - The feature view TTL is the same, so a historical lookup never carries a tick across a feed gap.
   - Online reads also check `now_ms - tick_ts_ms` explicitly, allowing `allowed_lateness_ms` for the tick to be emitted and written.
4. **The online writer coalesces and runs in every bus layout** (review 3).
   - It is a pipeline worker on the `features` topic.
   - It drains whatever has arrived, keeps only the newest tick per symbol, and does one `write_to_online_store` in a thread.
   - Errors are counted and logged, never raised; writes, errors and lag go into the health line.
   - In `--role pipeline` it runs when `FEAST_ONLINE` is set. With `--bus kafka` it also runs alone as `--role featurestore`.
5. **UTC everywhere and fail-safe** (review 4).
   - Every `event_timestamp` is `pd.to_datetime(ts_ms, unit="ms", utc=True)`.
   - `/features/{symbol}` and `/score/online` return 503 when Feast is off, not installed or unreachable (Redis down), and 503 for a stale vector.
   - `/score` and startup never touch Feast.
6. **Offline store: an idempotent export.**
   - `python -m sentinalops.featurestore export` writes one Feast-ready Parquet file per hour of the frozen table (`event_timestamp`, `tick_ts_ms`, `symbol`, features) under `$DATA_DIR/feast/offline/`.
   - Hours already exported are skipped. The newest hour is rewritten, because it may still be growing.
   - `materialize` backfills the online store from it.
7. **Training frames** (`training_frame(store, entity_df, offline_dir)`) use `get_historical_features`.
   - Entity rows with no tick within the TTL before them are answered with NaN without asking Feast (decision 3 makes that the right answer anyway). That also avoids the Dask crash.
   - A test checks the frame equals the table, and that no future tick ever leaks in.
8. **Redis on Oracle** (review 5).
   - `setup.sh --feast` installs `redis-server` from apt: `bind 127.0.0.1`, `maxmemory 64mb`, `maxmemory-policy allkeys-lru`, `save ""`, `appendonly no`. It's a cache that the stream refills within a second.
   - The env file gets `FEAST_ONLINE=redis` and `FEAST_USAGE=False`; the monitor shows Redis.
   - Compose's `api` gets `FEAST_ONLINE=redis` and `FEAST_USAGE=False`.
   - `REDIS_URL` (`redis://host:port/db`) is converted to Feast's `host:port,db=N` form.
9. **Packaging.**
   - New extra `featurestore = ["feast[redis]>=0.60,<0.70", "pandas<3"]`.
   - `mlops` gets the same `feast[redis]` pin, so the two extras cannot conflict.
   - `fakeredis` goes in `dev`; CI installs the extra.
10. **REST verb.** `TASKS.md` 33.2 says `GET /score/{symbol}`. It's `POST /score/online` instead, because scoring writes to the ledger and the Prometheus counters, so it is not a safe, repeatable GET.
11. **Found while building: Feast flips Prometheus into multiprocess mode.**
    - Importing `feast.metrics` (lazily, on the first online read or write) sets `PROMETHEUS_MULTIPROC_DIR` and `PROMETHEUS_MULTIPROCESS_DIR` for gunicorn workers.
    - prometheus_client then backs every later metric with shared files, so the API's per-app counters leaked across registries (a test caught `count 2.0` for one score).
    - `sentinalops.featurestore` imports it once, removes the variables when they point at Feast's own temporary directory, and re-picks prometheus_client's value class.
    - Feast's `INFO` logs are capped at `WARNING`, which also keeps the CLI's JSON stdout clean.
