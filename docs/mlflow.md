# MLflow: experiment tracking and model registry

Design: `docs/design/mlflow-design.md`. MLflow is **opt-in**: set `MLFLOW_TRACKING_URI` to turn it on. Without it (or without the `mlflow` package) every tracking call is a no-op.

## What is logged

| Experiment | One run per | Contents |
|---|---|---|
| `sentinalops-train` | `python -m sentinalops.training.train` | params, `holdout_ap`, fit info, the model |
| `sentinalops-evaluate` | `python -m sentinalops.training.evaluate` | **Parent run:** data span, folds, stress share, `preliminary`, per-fold thresholds and base rates (as steps), `results.md` and `report.json`. **Child run per model:** `ap_mean` / `lift_mean` / `brier_mean` / … and per-fold `fold_ap` etc. (step = fold), plus latency |
| `sentinalops-heal` | heal attempt | live AP and matured labels that triggered it, window and counts, every gate's value and pass/fail, champion vs challenger scores, `gate_report.md` / `.json`, the challenger model; tag `outcome=promoted` or `rejected` |

## Model registry

Registered model: `sentinalops-stress-btcusdt`. It **mirrors** the file registry in `models/` (`registry.json`, `versions/vNNN.joblib`). That file registry stays in charge: serving loads `champion.joblib`, and an MLflow outage never stops predictions or healing.

| Alias | Points at |
|---|---|
| `champion` | the version being served |
| `shadow` | the previous champion while it scores in shadow after a promotion |
| `challenger` | the most recent challenger the gates rejected (tag `gates=failed`) |

Every MLflow version carries tag `sentinal_version=vNNN`, so it maps back to the file registry. The heal service syncs on start-up, and the mirror can be run by hand at any time:

```bash
MLFLOW_TRACKING_URI=http://127.0.0.1:5000 python -m sentinalops.heal.mlflow_mirror sync --registry models
```

It registers any missing versions in order, aligns the aliases, and prints what it changed (`already in sync` when nothing differs).

Load the champion from MLflow (for analysis; serving doesn't do this):

```python
import mlflow
model = mlflow.pyfunc.load_model("models:/sentinalops-stress-btcusdt@champion")
p = model.predict(features_df)   # stress probability per row
```

## Running it

- **Locally:** `docker compose up -d mlflow` gives a UI at http://127.0.0.1:5000 (bound to localhost only). Then `export MLFLOW_TRACKING_URI=http://127.0.0.1:5000`.
- **Tests and throwaway use:** `MLFLOW_TRACKING_URI=sqlite:///mlflow.db` works with no server.
- **Oracle VM:** `bash deploy/oracle/setup.sh --mlflow` installs MLflow into the project environment and runs it as the `sentinalops-mlflow` systemd service on `127.0.0.1:5000`. The data lives in `/var/lib/sentinalops/mlflow` (SQLite plus artifacts). `/etc/sentinalops.env` points the live and heal services at it. To open the UI from your PC, tunnel the port:

  ```bash
  ssh -L 5000:127.0.0.1:5000 ubuntu@<vm-ip>    # then open http://127.0.0.1:5000
  ```
