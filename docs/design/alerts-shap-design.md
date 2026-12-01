# Design: alert policy, severity tiers and SHAP explanations (chunk 35)

Date: 2026-12-01. Status: approved (option A, budget-based tiers).

## Intent

Turn per-second probabilities into alerts a person can act on: rare enough to trust, ranked by severity, explained by their drivers, and graded afterwards. Today every tick with `p >= alert_threshold` counts as an alert. Calibrated models at a 3–4% base rate almost never reach 0.5, and when stress does build the alert would fire every second.

## Approaches

- **A (chosen): budget-based tiers.** Each tier is defined by the share of ticks it may fire on. Its threshold is that quantile of the champion's own recent scores, so it works the same for calibrated forecasters and for detectors whose scores aren't probabilities, and it directly bounds false alarms per hour.
- **B: fixed probability thresholds.** Rejected: only meaningful for calibrated models, and it needs retuning with every model or base-rate change.

## Design

- **Config** (`alert_policy:` in the YAML, `AlertPolicyConfig`):
  - `tiers`: ordered `{name, budget, warmup_probability}`; defaults `watch` 1% / 0.30, `warning` 0.2% / 0.50, `critical` 0.05% / 0.70;
  - `window_minutes: 360` (the rolling score window);
  - `min_scores: 1800` (ticks needed before quantiles replace the warm-up probabilities);
  - `refresh_ticks: 60`, `close_after_ticks: 30` (hysteresis), `cooldown_seconds: 120`;
  - `explain_top_k: 3`, `explain_background: 200`.
- **`live/alerts.py`:**
  - `TierThresholds`: a rolling window of the champion's scores. It resets when the model version changes, refreshes quantiles every `refresh_ticks`, and uses the warm-up probabilities until `min_scores`. `tier(p)` returns the highest tier crossed, or `None`.
  - `AlertManager.update(prediction, features) -> list[AlertEvent]`: an episode state machine over champion predictions only (shadow ignored).
    - `open` when a tier is crossed and there is no open episode and no cooldown;
    - `escalate` when a higher tier is crossed;
    - `close` after `close_after_ticks` consecutive ticks below every tier, followed by `cooldown_seconds` before another `open`.
  - `AlertEvent(alert_id, kind, ts_ms, tier, probability, threshold, model_version, drivers)`. `alert_id` is derived from symbol, episode start and model version.
  - Episodes and tiers are pure functions of the score stream, so the same code runs offline in the evaluation.
- **`explain.py`:** `explain(model, features: dict, background: list[dict], top_k) -> Explanation(method, base_value, drivers[(feature, value, contribution, text)])`.
  - exact `shap.TreeExplainer` for tree estimators and `shap.LinearExplainer` for linear pipelines (inside the ArrayModel shells: attributions over the 34 + derived features, in the model's raw output space);
  - `shap.PermutationExplainer` on `predict_proba` with the recent background for anything else (detectors);
  - plain-language text from the sign and feature family, e.g. `depth_change_30s = -0.62: book thinning`;
  - runs only on `open` / `escalate`, off the event loop (`asyncio.to_thread`).
- **Ledger:** an append-only `alert_events` table (event rows, with triggers like the other tables).
  - `alert_episodes(since, until)` folds events into episodes: start, end, top tier, peak probability, drivers of the latest explained event;
  - `outcome` is `hit` if any matured outcome with label 1 lies in `[start, end]`, `false_alarm` if every outcome there has matured with none positive, and `pending` otherwise.
- **Live pipeline:** an `alerts` worker consumes `predictions`, keeps a background buffer of recent feature rows, publishes `alerts` events (a new bus topic) and writes them to the ledger. The health line adds open episodes, events by kind, and current tier thresholds.
- **API:**
  - `GET /alerts?since_ms=` returns episodes with their outcome;
  - `POST /explain` takes a feature tick and returns the drivers from the champion (background: recent ledger features).
- **Evaluation:**
  - per model and fold, tier thresholds are fitted on the training-period scores (budget quantiles) and the `AlertManager` is replayed over the test scores;
  - it reports episodes, hits, false alarms per hour and median lead per tier;
  - the report gains a tier table, and MLflow child runs get `tier_*` metrics.
- **Dependencies:** an `[explain]` extra with `shap>=0.45`. Without it, `explain` returns `method="unavailable"` and alerts still flow.

## Tests

- tier quantiles and warm-up;
- reset on a model-version change;
- episode open / escalate / close / cooldown on scripted score streams;
- a stable `alert_id`;
- exact SHAP for `gbm_v3`, `lgbm_v2` and `logit_v2`: contributions sum to the raw output minus the base value;
- the permutation explainer for a detector;
- text for the depth and spread families;
- ledger events are append-only and episode outcomes come out hit, false alarm or pending;
- the live replay emits episodes and stores explanations;
- the API endpoints;
- the evaluation tier table;
- latency: explanation never blocks scoring (scoring stays on the loop).

## Left to the builder

The exact feature-family wording, and the field layout of the API responses.
