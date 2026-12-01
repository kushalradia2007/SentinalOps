# Feature store (Feast + Redis)

Design: `docs/design/feast-redis-design.md`. Code: `src/sentinalops/featurestore/`.

One feature definition serves both sides:

```
live pipeline ──features──► online_store_writer ──► Redis (latest vector per symbol) ──► GET /features, POST /score/online
hourly feature table ──export──► Parquet offline store ──► training_frame (point-in-time join)
```

Feast is optional. With `FEAST_ONLINE` unset, nothing in the pipeline or the API changes, and `/score` never touches Feast.

## Definitions

They're generated from `configs/domain_liquidity.yaml`, so the store can never disagree with the model's inputs.

- **Entity:** `symbol`.
- **Feature view:** `liquidity_features`, holding the 34 model features (`Float64`) plus `tick_ts_ms` (`Int64`, the exact tick time; Feast's own online timestamps are whole seconds).
- **TTL:** `stale_data_seconds` (3 s). A point-in-time lookup never carries a tick across a feed gap the live pipeline would itself call stale.

The registry is `$DATA_DIR/feast/registry.db`. Every service applies the definitions on start (idempotent), so they can start in any order.

## Settings

| Variable | Meaning |
|---|---|
| `FEAST_ONLINE` | `redis`, `sqlite` (a file under `$DATA_DIR/feast`, for laptops and tests) or empty (off) |
| `REDIS_URL` | `redis://host:port/db`, converted to Feast's `host:port,db=N` |
| `FEAST_USAGE` | `False`. Feast 0.68 has no telemetry left; this covers older versions |

## Online store

- **Writer:**
  - It's a pipeline worker on the `features` topic, off the scoring path.
  - It drains whatever has arrived, keeps only the newest tick per symbol, and does one write in a thread.
  - A late or repeated tick never rolls the vector back.
  - Failed writes are counted and logged; the next tick overwrites them anyway.
  - The health line shows `feature_store: {writes, errors, last_tick_ms}`.
- **Where it runs:**
  - With `--role pipeline`, the writer runs whenever `FEAST_ONLINE` is set.
  - With `--bus kafka`, it can also run alone: `python -m sentinalops.live --bus kafka --role featurestore`.
- **`GET /features/{symbol}`:** the latest vector and its age. It returns 404 if nothing has been written yet, and 503 when Feast is off or Redis is unreachable.
- **`POST /score/online` `{"symbol": "BTCUSDT"}`** scores the latest vector with the champion.
  - It's a POST because it writes the ledger and the Prometheus counters.
  - The prediction carries the tick's own `ts_ms` and a stable id, so it joins its verified outcome. Repeat calls within one tick are one ledger row.
  - It refuses a vector older than `stale_data_seconds` plus the pipeline's 500 ms emit delay (503).

## Offline store and training frames

```
python -m sentinalops.featurestore export --table-dir data/features   # new or changed hours only
```

This writes one Feast-ready Parquet file per hour of the frozen feature table, with a UTC `event_timestamp`, under `$DATA_DIR/feast/offline/`. The table itself is untouched.

`offline.training_frame(store, entity_df, offline_dir, cfg)` returns the features as of each `(symbol, ts_ms)` row, with `get_historical_features`:
- Tests check that it equals the table row for row.
- A query one millisecond before a tick gets the previous tick, never the next one.
- A row with no tick in the TTL before it is answered with NaN without asking Feast. That's the right answer, and it also avoids Feast's Dask join crashing on such rows when the source has several files.

`python -m sentinalops.featurestore materialize --hours 1` loads the newest exported vector per symbol into Redis (for a demo, or after Redis was wiped). Live traffic refills it within a second anyway.

## Oracle

`bash setup.sh --feast` does the following:
- installs the `featurestore` extra and `redis-server`;
- configures Redis for local use only: `bind 127.0.0.1`, `maxmemory 64mb`, `allkeys-lru`, and no RDB or AOF (it's a cache the stream rebuilds);
- sets `FEAST_ONLINE=redis` in `/etc/sentinalops.env`;
- adds Redis to the monitor's services.

In `docker-compose.yml`, Redis is bound to localhost, with the same memory and persistence settings.

## Two things to know

- **pandas.** Feast 0.6x requires `pandas<3`, the same pin as the `drift` extra. Installing it moves `prometheus_client` to 0.24 and `tenacity` to 8.5; `pip check` is clean.
- **Prometheus.** Importing `feast.metrics` sets `PROMETHEUS_MULTIPROC_DIR` for the whole process, so every Prometheus metric created after it would live in shared files. That would make our per-app `/metrics` counters leak across registries. `sentinalops.featurestore` imports it once and removes the variables Feast set for itself. A test guards this.
