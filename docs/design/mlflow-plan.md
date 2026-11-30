# MLflow Tracking and Registry Implementation Plan

**Goal:** MLflow tracking for train, evaluate and heal runs, plus a registry mirror with aliases, never in the serving path.

**Architecture:** `tracking.Tracker` is a fail-safe wrapper. `heal/mlflow_mirror.RegistryMirror` mirrors `ModelRegistry` events through an optional callback. The training, evaluation and heal entry points take a tracker.

**Tech Stack:** MLflow 3.x (SQLite store in tests), scikit-learn/LightGBM models wrapped as a pyfunc.

**Spec:** `docs/design/mlflow-design.md`

## Global Constraints

- MLflow failures never raise into training, evaluation, heal or serving. The disabled tracker is a pure no-op.
- `mlflow` is optional at runtime: the core package imports without it.
- Tests use `sqlite:///<tmp>/mlflow.db`, never a server. `MLFLOW_DISABLE_AGENT_HINT=1` is set in the tests' environment.
- `log_model` passes `pip_requirements=["sentinalops"]` (no environment inference).
- No AI attribution anywhere.

## Review Focus

1. MLflow unreachable (bad URI or server down) during a heal cycle: the cycle completes, a warning is logged. Task 1 and Task 3.
2. `mlflow` not installed: `get_tracker()` is a no-op and everything runs. Task 1.
3. File registry and MLflow out of step (MLflow added after versions exist): `sync` backfills in order, and the aliases match. Task 4.
4. A rollback during a shadow period: `champion` moves back and `shadow` is removed in MLflow. Task 4.
5. Evaluation with a skipped fold: the parent run still logs and the child metrics ignore the skipped fold. Task 2.

---

### Task 1: Tracker

**Files:** Create `src/sentinalops/tracking.py`, `tests/test_tracking.py`; Modify `src/sentinalops/config.py` (`mlflow_tracking_uri` default `""`), `pyproject.toml` (`mlflow>=3.10,<4` in `mlops` and `dev`).

**Produces:**
- `Tracker(uri: str | None, experiment: str)` with `.enabled`, `run(name, tags=None, nested=False)` (a context manager yielding the run id or `None`), `log_params(dict)`, `log_metrics(dict, step=None)` (skips `None` and NaN), `log_dict(obj, name)`, `log_text(text, name)`, `log_artifact(path)` and `log_model(model, name="model", tags=None) -> str | None`.
- `get_tracker(experiment, settings=None) -> Tracker`.
- `SentinalPyfunc(mlflow.pyfunc.PythonModel)`, defined lazily.

**Tests:**
- `test_disabled_tracker_is_noop` (empty URI: every call returns `None`, no files created);
- `test_logs_params_metrics_and_model_to_sqlite` (the run exists with its params and metrics; `mlflow.pyfunc.load_model(uri).predict(df)` equals the joblib model's probabilities);
- `test_unreachable_server_never_raises` (URI `http://127.0.0.1:9` with a short timeout: calls return `None`, a warning is logged);
- `test_nan_and_none_metrics_skipped`.

### Task 2: Train and evaluate runs

**Files:** Modify `training/train.py` (`main` logs a run), `training/evaluate.py` (`main` logs parent and child runs), `training/train_baseline.py` (drop its ad-hoc MLflow block, use the tracker). Test: `tests/test_tracking.py`.

**Tests:**
- `test_train_cli_logs_run_and_model` (with `MLFLOW_TRACKING_URI` set to SQLite: one run in `sentinalops-train` with `holdout_ap` and the model);
- `test_evaluate_logs_parent_and_child_runs` (a 4 h synthetic recording, 1 fold, 2 models: a parent run with the `preliminary` param and `results.md` artifact, one child per model with `ap_mean`, and fold metrics with step = fold index; a skipped fold adds no step).

### Task 3: Heal attempt runs

**Files:** Modify `heal/controller.py` (`HealController(…, tracker=None)`; `_retrain` logs the window, counts, gates, reports and the challenger, tag `outcome`), `live/heal_service.py` (passes `get_tracker("sentinalops-heal")`). Test: `tests/test_tracking.py`.

**Tests:**
- `test_heal_attempt_logged_with_gates` (drive the heal story to its first promoted attempt with a SQLite tracker: the run has `gate_*_passed` metrics, a `gate_report.md` artifact and tag `outcome=promoted`);
- `test_heal_works_when_mlflow_is_down` (the tracker's URI is unreachable: the heal story's assertions are unchanged).

### Task 4: Registry mirror and sync

**Files:** Create `src/sentinalops/heal/mlflow_mirror.py`; Modify `heal/registry.py` (`ModelRegistry(root, on_event=None)`; `register`/`promote`/`end_shadow`/`rollback`/`log_event` call `on_event(kind, details)` after their own write, wrapped so a failure is only logged). Wire it in `heal_service.py` and the controller's rejected path. Test: `tests/test_mlflow_mirror.py`.

**Produces:** `RegistryMirror(tracker, name="sentinalops-stress-btcusdt")` with `__call__(kind, details)` and `sync(registry) -> list[str]` (the changes made), plus the CLI `python -m sentinalops.heal.mlflow_mirror sync --registry models`.

**Tests:**
- `test_promote_shadow_rollback_mirrored` (register v001 and v002, promote v001, then promote v002 with a shadow: `champion`→v002, `shadow`→v001; rollback: `champion`→v001, no `shadow`);
- `test_rejected_challenger_alias`;
- `test_sync_backfills_existing_registry_in_order` (a registry made without the mirror: `sync` creates both versions tagged `v001`/`v002` and sets `champion`; a second `sync` changes nothing);
- `test_mirror_failure_does_not_break_registry` (a mirror that raises: the promote still happens on disk).

### Task 5: Deploy and docs

**Files:** Modify `docker-compose.yml` (mlflow bound to `127.0.0.1:5000`, volume `/var/lib/sentinalops/mlflow` via `MLFLOW_DATA` default `./mlruns`), `deploy/oracle/setup.sh` (`--mlflow`: compose up of the mlflow service, an env line, a wait for port 5000), `deploy/oracle/monitor.py` (an MLflow status line), `deploy/oracle/redpanda-compose.yml` unchanged; Create `deploy/oracle/mlflow-compose.yml`; Docs `docs/mlflow.md` (what is logged, aliases, `sync`, how to open the UI over an SSH tunnel). Tests: extend `tests/test_deploy_files.py`.

- [ ] Each task: failing tests first, then implement, then the full suite plus `ruff check . --no-cache`, then commit.
