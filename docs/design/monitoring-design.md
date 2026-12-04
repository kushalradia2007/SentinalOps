# Prometheus metrics, alert rules and Grafana: design

Status: built (branch `feat/monitoring`). Chunks 37, 39.1-39.4, 40 and 41. Reference: `docs/metrics.md`.

## Before

- The API exported three metrics; the recorder exported a few gauges.
- The live pipeline and the heal service reported only through their 60-second JSON health lines.
- Grafana had a datasource and nothing else.
- There was no live anomaly score: the detectors ran offline only.

## Decisions

- **One catalogue** (`metrics.CATALOG`) of every name, type and help text. Tests fail when:
  - a process exports a series that is not in it;
  - an alert rule or dashboard panel uses one that is not in it;
  - the committed dashboard differs from `scripts/build_dashboard.py`.

  A rename cannot silently empty a panel or disarm a rule.
- **Read at scrape time, not counted twice.**
  - Counters the processes already keep (events, ticks, ledger writes, feed reconnects, registry promotions) are read by custom collectors when Prometheus scrapes.
  - Nothing new runs on the hot path, and the numbers always match the health line.
  - Only market gauges, the probability and anomaly histograms, and the tick-to-publish delay are observed per tick, through one hook next to the drift monitor. That hook never raises.
- **Each process serves its own endpoint** on 127.0.0.1: the pipeline on 9110, heal on 9111. The API keeps `/metrics` on its own port. Containers set `METRICS_ADDR=0.0.0.0` and publish no ports.
- **Feed health is one gauge** (`feed_healthy`). It is 1 only when the newest event is within the stale limit *and* the last tick had valid features. A connected feed in warm-up after an outage still counts as unhealthy, because no predictions are being made.
- **Live quality uses a matured window and a matched alert budget.**
  - The heal service already computes AP and Brier over the metrics window. `heal/quality.py` adds precision, recall and false alarms per hour.
  - Each model alerts on its own top 1% (the watch tier's budget), because the fixed 0.5 threshold is meaningless for a calibrated model with a 2.8% base rate, and for a rank score.
  - The persistence baseline is scored on the same rows from the feature snapshots stored in the ledger, so the gap is always visible (39.2).
  - An empty window gives NaN plus sample counts, never an error (39.4).
- **Anomaly score:** `zscore_v1` runs beside the champion (about 1 ms per tick), for the Anomaly Intelligence row. It is monitoring only.
- **Alert rules:**
  - The three TASKS rules (ModelDriftHigh, ReliabilityDropped, FeedStale).
  - TargetDown, ScoringErrors and LateEvents.
  - HealLoopStalled.
  - No Alertmanager yet: alerts show in Prometheus and Grafana. Notifications (email, Telegram) can be added later without changing the rules.
- **Dashboard:** generated from Python, provisioned, and not editable in the UI, so the repo is the source of truth.
  - Six rows: the five from TASKS 41.1-41.5, plus Serving and Pipeline Health.
  - A "Model Healed" marker comes from `changes(sentinalops_model_promotions_total[1m]) > 0`, and a red one for rollbacks.
- **Deploy:**
  - compose gains the `live` and `heal` services, and pins Prometheus 3.16.0 and Grafana 13.3.2. The UIs bind to localhost and the Grafana password comes from `.env`.
  - The no-sudo kit gets `setup.sh --monitoring`. It downloads both official releases, verifies their SHA-256 against the published sums before unpacking, and writes a Prometheus config with 127.0.0.1 targets.
  - Grafana runs from the tarball with `GF_*` paths under `state/`, and provisioning comes straight from the repo.
  - A random admin password is written once to the private env file.
- **CI** runs `promtool check rules` and `promtool check config` in the official Prometheus image.
