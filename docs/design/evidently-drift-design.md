# Evidently drift reports: design

Status: built (branch `feat/evidently-drift`). User-facing doc: `docs/drift.md`.

## Goal

A periodic, human-readable data-drift report over live traffic. It complements the per-tick ADWIN monitor and, like it, **never** triggers a retrain.

## Decisions

1. **pandas.** Evidently 0.7.23, the newest release, crashes on import under pandas 3 (`infer_dtype_from_object` was removed). Options:
   - pin pandas below 3 for the whole project;
   - run Evidently in a separate environment;
   - write our own PSI/KS reports.

   The full suite (390 tests) passes on pandas 2.3.3, so the pin is put in a new `drift` extra (`evidently>=0.7,<0.8`, `pandas<3`). The base install stays unpinned. The `mlops` extra no longer lists Evidently, because unpinned it would pull a broken pair.
2. **Where it runs:** in the heal service, after each tick, at most once per `drift_report_every_min` (60). That process already reads the ledger and registry, runs niced and single-threaded, and talks to MLflow, so no new service or timer is needed. A CLI covers manual runs.
3. **Reference window.** The champion's training window (`window` in registry metadata, written by heal retrains) when it ends before the current hour starts. Otherwise the trailing 24 hours, so a freshly installed model, or one retrained on data overlapping the current hour, still gets a report. The choice is recorded as `reference_source`.
4. **Columns:**
   - All 34 features, read from the ledger's feature snapshots, one row per tick.
   - The champion's probability, recomputed on both windows with the same model. Probabilities stored in the ledger can come from different model versions, which would show model changes as "drift".
   - Every column is declared numerical, so Evidently never mistakes a low-cardinality feature for a category.
5. **Verdict.** Evidently's `DataDriftPreset(drift_share=cfg.drift_threshold)`. A column drifts when its p-value is below, or its distance at or above, Evidently's per-method threshold. The report drifts when the drifted share reaches `drift_threshold`.
6. **Fail-safe:** `unavailable`, `insufficient_data` (fewer than 200 rows in a window) and `failed` are statuses, not exceptions. The heal tick and API never raise because of a report.
7. **Cost:**
   - About 20–30 s per run on one core, because the reference is sampled to 20,000 rows.
   - The HTML is about 6 MB, so only a day of HTML is kept. A week of JSON summaries is kept (about 10 kB each).
8. **Telemetry off.** `ITERATIVE_DO_NOT_TRACK` and `DO_NOT_TRACK` are set in code before import and in `/etc/sentinalops.env`.

## Surfaces

- JSON and HTML under `$DATA_DIR/reports/drift/`.
- `GET /drift` (newest summary).
- `drift_report` in the heal health line.
- An MLflow run `drift-report`, with the metrics, the summary and the HTML artifact.

## Tests

`tests/test_drift_report.py`:
- a planted shift is flagged and a stable stream is not;
- too little data, a missing Evidently and a broken run all degrade without raising;
- constant columns and NaN values keep the JSON strict;
- shadow rows are deduplicated;
- window selection (training, trailing, and the overlap fallback);
- the files written, retention, and the champion-scored probability column;
- the heal cadence and MLflow logging;
- `GET /drift`.

`tests/test_deploy_files.py` checks the extra, the pin and the telemetry env.
