# Design: MLflow tracking and registry (chunks 26.6, 32, 43.5)

Date: 2026-11-30. Status: approved (option A).

## Intent

Every experiment and every model change should be visible and traceable in MLflow: training runs, evaluation runs, heal attempts, and a model registry with `champion` / `challenger` / `shadow` aliases. This shows a complete MLOps lifecycle without making MLflow a single point of failure for live predictions.

## Approaches

- **A (chosen): the file registry stays in charge, MLflow mirrors it.** Serving keeps loading `champion.joblib`, with its atomic swap and hot reload. Every register, promote, shadow change and rollback is mirrored to the MLflow registry, and `sync` backfills anything missed. An MLflow outage never stops predictions or healing.
- **B: MLflow in charge** (serving loads `models:/…@champion`). Rejected: an outage would stop predictions, and the swap and reload safety would have to be rebuilt on top of MLflow.

## Goals and anti-goals

- **Goals:** a tracking wrapper that does nothing when disabled; runs for train, evaluate and heal; a registry mirror with aliases; a `sync` command; deployment on Oracle.
- **Anti-goals:**
  - any heal or serving failure caused by MLflow;
  - silent divergence between the file registry and MLflow (the `sync` command reconciles them and reports differences);
  - slow heal cycles (environment inference is skipped by passing explicit requirements).

## Design

- **`src/sentinalops/tracking.py`:**
  - `Tracker(uri: str | None)`: a no-op when `uri` is empty or `mlflow` isn't installed;
  - every method catches exceptions, logs a warning and returns `None`;
  - methods: `run(name, tags)` (a context manager, nesting allowed), `log_params`, `log_metrics(dict, step=None)`, `log_artifact(path)`, `log_text(text, name)`, `log_model(model, name) -> model_uri | None`;
  - `get_tracker()` reads `Settings.mlflow_tracking_uri`. The settings default changes from `http://localhost:5000` to empty (opt-in): `MLFLOW_TRACKING_URI` turns it on.
- **Model logging:** an `mlflow.pyfunc.PythonModel` (`SentinalPyfunc`) wraps the joblib file. `predict` returns the stress probability, `pip_requirements=["sentinalops"]`, and tags hold the model name, version, params and fit info.
- **Runs:**
  - `training.train`: params, recipe, holdout AP and the logged model. Experiment `sentinalops-train`.
  - `training.evaluate`: a parent run per invocation (stress share, folds, span, preliminary flag), with a child run per model holding summary metrics (`ap_mean`, `lift_mean` and so on), per-fold metrics as steps, fitted thresholds per fold, and `results.md` / JSON as artifacts. Experiment `sentinalops-evaluate`.
  - **heal attempt** (`HealController._retrain`): the window, counts, every gate value and pass/fail, the gate report (Markdown and JSON) and the challenger model, tagged `promoted` or `rejected`. Experiment `sentinalops-heal`.
- **Registry mirror (`src/sentinalops/heal/mlflow_mirror.py`):**
  - `RegistryMirror(tracker, registered_name="sentinalops-stress-btcusdt")`, hooked into `ModelRegistry` through an optional `on_event` callback (no hook = unchanged behaviour);
  - `register` logs the model and creates an MLflow version tagged `sentinal_version=vNNN`;
  - `promote` sets alias `champion` (and `shadow` for the previous champion while it shadows); `rollback` moves `champion` back and removes `shadow`; `end_shadow` removes `shadow`; a rejected challenger gets alias `challenger` (the latest rejected one) and tag `gates=failed`.
  - The mapping is by tag, not by number: MLflow version numbers may differ from `vNNN` after a backfill.
- **`python -m sentinalops.heal.mlflow_mirror sync`:** reads `registry.json`, registers any `vNNN` missing in MLflow in order, sets the aliases to match the current state, and prints what it changed.
- **Dependencies:** `mlflow>=3.10,<4` goes into `[mlops]` and `[dev]` (CI tests against a temporary SQLite store), and is not a core dependency. The live service runs without it.
- **Deployment:** the compose `mlflow` service is bound to `127.0.0.1:5000` with a volume under `/var/lib/sentinalops/mlflow`. `setup.sh --mlflow` starts it and sets `MLFLOW_TRACKING_URI=http://127.0.0.1:5000` in `/etc/sentinalops.env`. `setup.sh` already installs the `aiokafka` extra the same way. The monitor shows the MLflow service status.

## Left to the builder

Run and experiment naming details, metric key names, and how the per-fold step metrics are laid out.
