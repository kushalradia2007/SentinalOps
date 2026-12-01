# Drift reports (Evidently)

Design: `docs/design/evidently-drift-design.md`. Code: `src/sentinalops/monitoring/drift_report.py`.

SentinalOps watches drift in two ways, and neither one triggers a retrain:

| | Live ADWIN monitor (`live/drift.py`) | Evidently report (this page) |
|---|---|---|
| When | every tick, in the live pipeline | hourly, in the heal service |
| What | 5 `drift_watch` features plus the probability stream | all 34 features plus the champion's probability |
| Output | change points in `drift.json` and the heal health line | an HTML report for people and a JSON summary for code |

Retraining is decided only by a measured drop in matured-label AP (`docs/healing.md`). Drift explains *why* that might happen. It is not proof that the model got worse.

## What a report compares

- **Current:** the last hour of feature ticks from the prediction ledger (one row per tick; shadow rows are dropped).
- **Reference:** the champion's training window, when the registry recorded one (heal-promoted models do) and it ends before the current hour. Otherwise it's the 24 hours before the current hour. The summary's `reference_source` says which one was used (`champion_training` or `trailing`).
- **Columns:** every model feature, plus `stress_probability`, the current champion's score recomputed on both windows, so both sides come from the same model.

Evidently picks a test per column: Kolmogorov–Smirnov p-value for small samples, normed Wasserstein distance for larger ones. The report is `drifted` when the share of drifted columns reaches `drift_threshold` (0.3, in `configs/domain_liquidity.yaml`). The reference is sampled down to 20,000 rows. A full-size report (a day against an hour) takes about 20–30 s on one core.

Each window needs at least 200 rows. With fewer, the summary says `insufficient_data`, and nothing is tested.

## Where reports go

`$DATA_DIR/reports/drift/drift-<generated_ms>.html` and `.json`. The JSON summaries are kept for a week. The HTML reports (about 6 MB each) are kept for a day.

```json
{"status": "ok", "drifted": true, "drift_share": 0.41, "threshold": 0.3,
 "drifted_columns": ["depth_top5", "rel_spread", "..."],
 "columns": {"rel_spread": {"method": "Wasserstein distance (normed)", "threshold": 0.1, "value": 0.23, "drifted": true}},
 "reference_source": "champion_training", "reference_rows": 20000, "current_rows": 3600,
 "generated_ms": 1764547200000, "model_version": "v003", "html": "drift-1764547200000.html"}
```

`status` is `ok`, `insufficient_data`, `unavailable` (Evidently not installed) or `failed` (the error is in `error`). None of these stop a service.

## Reading it

- `GET /drift` on the API returns the newest summary (`{"status": "none"}` before the first one).
- The heal service's health line carries `drift_report` (status, drifted, share, drifted columns).
- With MLflow on, every `ok` report is a run named `drift-report` in the `sentinalops-heal` experiment. The run holds the metrics `drift_share`, `drifted` and `drifted_columns`, the JSON summary, and the HTML report as an artifact.
- By hand: `python -m sentinalops.monitoring.drift_report --current-hours 1 --reference-hours 24` (it reads `DATA_DIR`, `MODEL_PATH` and `DOMAIN_CONFIG` like the services do).

## Install, pandas and telemetry

`pip install -e .[drift]`. The Oracle setup and CI install it.

- **pandas.** Evidently 0.7.23, the newest release, fails to import under pandas 3. So the `drift` extra pins `pandas<3`. The full test suite passes on pandas 2.3.3. Drop the pin when Evidently supports pandas 3.
- **Telemetry.** Evidently sends anonymous usage data unless told not to. The code sets `ITERATIVE_DO_NOT_TRACK=1` and `DO_NOT_TRACK=1` before importing it, and the Oracle setup writes both to `/etc/sentinalops.env`.
