# Alerts: severity tiers, episodes and SHAP explanations

Design: `docs/design/alerts-shap-design.md`. Config: the `alert_policy:` block in `configs/domain_liquidity.yaml`.

## Severity tiers: alert budgets

A tier is defined by how often it may fire, not by a fixed probability:

| Tier | Budget (share of ticks) | Warm-up probability |
|---|---|---|
| `watch` | 1% | 0.30 |
| `warning` | 0.2% | 0.50 |
| `critical` | 0.05% | 0.70 |

Each tier's threshold is that upper quantile of the champion's own scores over the last `window_minutes` (6 h). So the same policy works for calibrated forecasters and for anomaly detectors whose scores aren't probabilities, and the false-alarm rate is bounded by design. When the champion changes, the window resets, and the warm-up probabilities apply until `min_scores` (30 minutes of ticks) are in.

## Alert episodes

One stress build-up produces **one** alert, not one per second:

- `open`: the first tick crossing any tier (unless a cooldown is running);
- `escalate`: a tick crosses a higher tier than the episode has reached;
- `close`: `close_after_ticks` (30) consecutive ticks below every tier; then `cooldown_seconds` (120) before another `open`.

Only the champion's predictions drive episodes; the shadow is ignored.

## Why it alerted: SHAP drivers

Every `open` and `escalate` is explained by the top `explain_top_k` (3) drivers. The work runs in a background thread, so scoring never waits.

| Model type | Method |
|---|---|
| gradient boosting, LightGBM | exact `shap.TreeExplainer` (log-odds, before calibration) |
| logistic models | exact `shap.LinearExplainer` against recent live ticks |
| anomaly detectors, anything else | `shap.PermutationExplainer` on the model's own score, against recent live ticks |

Drivers come in plain words, for example `depth_change_30s = -0.62: book thinning (raises risk)`. Tests check that exact attributions add up to each model's raw output.

Install with the `[explain]` extra (`shap`). Without it, alerts still flow, with `explain_method: unavailable`.

## Where alerts go

- the `alerts` bus topic (in-memory or Kafka);
- the ledger's append-only `alert_events` table. `Ledger.alert_episodes()` folds the events into episodes and grades each one once its horizon has matured:
  - **`hit`**: stress followed;
  - **`false_alarm`**: no stress followed;
  - **`pending`**: not matured yet;
- `GET /alerts?since_ms=…` returns those episodes;
- `POST /explain` returns the champion's probability for any feature tick, plus its drivers;
- the `live health` line shows the open episode, event counts and current tier thresholds.

## Alert quality in the evaluation

`python -m sentinalops.training.evaluate` replays the same policy per model and fold. The tier thresholds come from the training-period scores, and the episodes are replayed over the test period. The report gives each model's **alert precision** (the share of episodes followed by stress), **false alarms per hour** and **median lead** per tier. These are also logged to MLflow.
