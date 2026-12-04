# Metrics

Code: `src/sentinalops/metrics.py` (the catalogue), `heal/quality.py` (live quality). Alert rules: `infra/prometheus/alerts.yml`. Dashboard: `infra/grafana/dashboards/sentinalops.json`, built by `scripts/build_dashboard.py`. Design: `docs/design/monitoring-design.md`.

## Where the metrics come from

| Process | Endpoint | Prometheus job |
|---|---|---|
| Live pipeline | `127.0.0.1:9110/metrics` (`--metrics-port`) | `sentinalops-pipeline` |
| Heal service | `127.0.0.1:9111/metrics` (`--metrics-port`) | `sentinalops-heal` |
| API | `:8000/metrics/` | `sentinalops-api` |
| Recorder | `:9108/metrics` (`--metrics-port`) | `sentinalops-recorder` (compose only) |

The endpoints bind to 127.0.0.1. Inside docker compose, `METRICS_ADDR=0.0.0.0` makes them reachable on the compose network; no ports are published.

## Naming guide (task 37.5)

1. **Prefix everything with `sentinalops_`.** The recorder's older `recorder_*` gauges are the one exception.
2. **Use base units in the name:** `_seconds` and `_ratio`. Probabilities and shares are plain 0-1 numbers. Never use milliseconds in a metric, even though the code uses `ts_ms`.
3. **Counters end in `_total`** and only go up. Prometheus works out rates. A restart resets a counter, which `rate()` and `increase()` handle.
4. **Gauges hold the latest value.** "Last" values, such as `stress_probability_last`, say so in the name.
5. **Labels have few values:**
   - `role`: champion or shadow.
   - `model`: champion or baseline.
   - `version`: changes only on promotion. The old series is removed, so only one version per role is live.
   - `stream`, `kind`, `state`, `tier`.
   - API `route` is the route template (`/features/{symbol}`), never the raw path, so clients cannot create new series.
6. **NaN means "no verdict", not zero.** The live-quality gauges are NaN when the window holds no stress outcome (task 39.4). `sentinalops_live_samples` and `sentinalops_live_positives` say why.
7. **Every metric is in `metrics.CATALOG`.** A test fails if a process exports a name that is not there. Another fails if a rule or a dashboard panel uses one that is not there.

## Alert rules and their tests

`infra/prometheus/alerts.yml` holds seven rules: ModelDriftHigh, ReliabilityDropped, FeedStale, TargetDown, ScoringErrors, LateEvents and HealLoopStalled.
- `infra/prometheus/alerts_test.yml` feeds synthetic series into each one and checks it fires, or stays quiet, at the right time. Run it with `promtool test rules infra/prometheus/alerts_test.yml`; CI runs it too.
- This is how each alert is triggered on purpose (task 40.6) without stopping the live feed.
- There is no Alertmanager: firing alerts show in Prometheus (Alerts tab) and Grafana.

## Grafana access

- Anyone who can reach the UI can view the dashboards read-only (anonymous Viewer). The UI binds to localhost; reach it through an SSH tunnel.
- Editing needs the `admin` login. The password is `GF_SECURITY_ADMIN_PASSWORD`: in `.env` for compose, and in `/project/sentinalops.env` (mode 600) for the no-sudo deploy.
- The dashboard is provisioned from the repo and not editable in the UI. Change `scripts/build_dashboard.py` and run it.

## Live quality: what "precision at the 1% budget" means

The heal service scores matured, non-void predictions of the last `heal.metrics_window_minutes` (60) after every cycle (every 5 min).
- **Two models on the same ticks:** the champion, and the persistence baseline (`persistence_v1`, trained by `setup.sh` as `baseline.joblib`).
- **Precision, recall and false alarms per hour are measured at a matched alert budget.** Each model alerts on its own top 1% of the window's ticks, the watch tier's budget.
  - The fixed 0.5 threshold says nothing about a calibrated model whose probabilities rarely reach it.
  - The baseline is a rank score with no probability scale at all.
- **AP** compares the two models' rankings over the whole window. The baseline's Brier score means little.

## The anomaly score

`sentinalops_anomaly_score*` is `zscore_v1` (`anomaly.joblib`), scored on every feature tick next to the champion.
- **What it measures:** the mean absolute z-score of six liquidity features against the training data, mapped to 0-1 (0.5 = typical).
- **It is monitoring only:** it never alerts or retrains. About 1 ms per tick.
- **If the file is missing:** the series is empty.

## All metrics

### Market (per tick)

| Metric | Type | Meaning |
|---|---|---|
| `sentinalops_market_rel_spread` | gauge | Relative bid-ask spread of the latest tick |
| `sentinalops_market_bid_depth` | gauge | Top-5 bid depth (base asset) of the latest tick |
| `sentinalops_market_ask_depth` | gauge | Top-5 ask depth (base asset) of the latest tick |
| `sentinalops_market_depth_top5` | gauge | Top-5 depth, both sides, of the latest tick |
| `sentinalops_market_depth_imbalance` | gauge | Top-5 depth imbalance (bid - ask) / (bid + ask) |
| `sentinalops_market_trades_per_second` | gauge | Trades in the last second |
| `sentinalops_market_realized_vol_30s` | gauge | Realized volatility over 30 s |

### Forecast, anomaly and alerts

| Metric | Type | Meaning |
|---|---|---|
| `sentinalops_stress_probability` | histogram | Stress probability per scored tick, by role |
| `sentinalops_stress_probability_last` | gauge | Latest stress probability, by role |
| `sentinalops_anomaly_score` | histogram | Anomaly score (zscore_v1, 0-1) per tick |
| `sentinalops_anomaly_score_last` | gauge | Latest anomaly score (zscore_v1, 0-1) |
| `sentinalops_tick_publish_delay_seconds` | histogram | Tick time to prediction published (includes lateness) |
| `sentinalops_alert_threshold` | gauge | Fixed alert threshold on the stress probability |
| `sentinalops_alert_tier_threshold` | gauge | Current probability threshold of each alert tier |
| `sentinalops_alert_severity` | gauge | Open alert episode's tier: 0 none, 1 watch, 2 warning, 3 critical |
| `sentinalops_alert_events_total` | counter | Alert episode events, by kind |
| `sentinalops_model_info` | gauge | 1 for the model version serving each role |

### Pipeline and feed health

| Metric | Type | Meaning |
|---|---|---|
| `sentinalops_events_total` | counter | Raw events processed, by stream |
| `sentinalops_late_events_total` | counter | Events that arrived after their tick (must stay 0) |
| `sentinalops_ticks_total` | counter | Ticks due, by state (features or suspended) |
| `sentinalops_predictions_total` | counter | Predictions made, by role |
| `sentinalops_scoring_errors_total` | counter | Ticks the champion could not score |
| `sentinalops_worker_errors_total` | counter | Rows a pipeline worker failed on |
| `sentinalops_bus_drops_total` | counter | Messages dropped by a full bus queue |
| `sentinalops_ledger_writes_total` | counter | Ledger rows written, by kind |
| `sentinalops_ledger_errors_total` | counter | Failed ledger writes |
| `sentinalops_outcomes_total` | counter | Outcomes verified, by result (stress, calm, void) |
| `sentinalops_feature_store_writes_total` | counter | Online feature-store rows written |
| `sentinalops_feature_store_errors_total` | counter | Failed online feature-store writes |
| `sentinalops_feed_healthy` | gauge | 1 when the feed is fresh and the last tick had features, else 0 |
| `sentinalops_feed_last_event_age_seconds` | gauge | Seconds since the newest raw event |
| `sentinalops_feed_lag_seconds` | gauge | Receive time minus exchange time of the latest trade |
| `sentinalops_feed_reconnects_total` | counter | WebSocket reconnects |
| `sentinalops_feed_gaps_total` | counter | Feed gaps logged |
| `sentinalops_drift_detections_total` | counter | ADWIN drift detections on the live stream, by stream |

### Live quality and self-healing (heal service)

| Metric | Type | Meaning |
|---|---|---|
| `sentinalops_live_ap` | gauge | Average precision of matured predictions in the window, by model |
| `sentinalops_live_brier` | gauge | Brier score of matured predictions in the window, by model |
| `sentinalops_live_precision` | gauge | Precision at the alert threshold in the window, by model |
| `sentinalops_live_recall` | gauge | Recall at the alert threshold in the window, by model |
| `sentinalops_live_false_alarms_per_hour` | gauge | Alerts on calm outcomes per hour in the window, by model |
| `sentinalops_live_base_rate` | gauge | Share of matured predictions that were stress, in the window |
| `sentinalops_live_samples` | gauge | Matured, non-void predictions in the window |
| `sentinalops_live_positives` | gauge | Stress outcomes among them |
| `sentinalops_model_degraded` | gauge | 1 when live AP is below the champion's reference by the margin |
| `sentinalops_matured_labels` | gauge | Matured labels since the champion was promoted |
| `sentinalops_champion_reference_ap` | gauge | The champion's holdout AP (the degradation reference) |
| `sentinalops_model_promotions_total` | counter | Champion promotions (bootstrap, manual and healed) |
| `sentinalops_model_rollbacks_total` | counter | Champion rollbacks |
| `sentinalops_heal_attempts_total` | counter | Retrains the heal loop started |
| `sentinalops_heal_rejections_total` | counter | Challengers the gates rejected |
| `sentinalops_heal_last_cycle_timestamp_seconds` | gauge | When the heal loop last finished a cycle |
| `sentinalops_drift_share` | gauge | Share of features drifted in the last Evidently report |
| `sentinalops_drift_report_timestamp_seconds` | gauge | When the last Evidently report was generated |

### API

| Metric | Type | Meaning |
|---|---|---|
| `sentinalops_http_requests_total` | counter | API requests, by method, route and status |
| `sentinalops_http_request_duration_seconds` | histogram | API request latency, by method and route |

## Screenshots (IITM server, 4 Dec 2026)

Live data from the first deploy. The 80% feature drift is real: today's thin-book regime against the champion's training window.

| | |
|---|---|
| ![Live market and anomaly rows](images/monitoring/grafana-market-anomaly.jpg) | ![Predictive row](images/monitoring/grafana-predictive.jpg) |
| ![Reliability and self-healing rows](images/monitoring/grafana-reliability-healing.jpg) | ![All Prometheus targets up](images/monitoring/prometheus-targets-up.jpg) |
| ![ModelDriftHigh firing](images/monitoring/prometheus-alert-firing.jpg) | |
