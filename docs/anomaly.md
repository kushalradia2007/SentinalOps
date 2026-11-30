# Anomaly detection and drift monitoring

Design: `docs/design/anomaly-detectors-design.md`. Install with the `[anomaly]` extra, taking PyTorch from its CPU-only index (the default PyPI build pulls in several GB of CUDA libraries):

```bash
pip install -e ".[anomaly]" --extra-index-url https://download.pytorch.org/whl/cpu
```

## Detectors

Unsupervised detectors are **model packages** like the forecasters. `fit` ignores the labels (the autoencoder only uses them to keep calm ticks), and `predict_proba` turns the anomaly score into (0, 1) with `ScoreMap`: `0.5 + 0.5·z/(1+|z|)` of the robust z-score against training scores. That map is strictly increasing and never saturates, so each detector's ranking is its own. Because detectors use the same model contract, `python -m sentinalops.training.evaluate` scores them on the same folds as the forecasters, MLflow tracks them, and any of them can be served.

| Package | Method | Notes |
|---|---|---|
| `zscore_v1` | mean absolute z-score of spread, depth, imbalance, depth change, intensity and volatility | the simple statistical baseline |
| `iforest_v1` | scikit-learn IsolationForest, 64 trees | tree count chosen for single-tick latency (200 trees: 44 ms p99) |
| `ecod_v1`, `copod_v1` | PyOD ECOD / COPOD (parameter-free) | fitted and verified with PyOD; scored by a fixed-reference ECDF (`models/common/ecdf_v1.py`) that equals PyOD's score for each single row (checked on every fit), in about 1 ms instead of 16 ms, with identical batch and live scores |
| `autoencoder_v1` | PyTorch MLP 34→16→8→16→34, trained on calm ticks, early stopping on the newest 15% | inference in NumPy, so serving doesn't load torch |
| `hst_v1` | River Half-Space Trees, learning one tick at a time | 8 key features, min-max scaled with training ranges |

All of them live under `models/` and follow the same frozen-package rule. The shared shell is `models/common/detector_v1.py` (also frozen).

## Drift monitoring (River ADWIN)

`live/drift.py` keeps one ADWIN detector per `drift_watch` feature in the domain config, plus one on the champion's probability stream. The live pipeline feeds it every scored tick:

- the `live health` line reports drift counts and the time of the last drift;
- recent events are saved to `data/drift.json`;
- the heal service reads that file and reports `recent_drift` in its `heal health` line.

**Drift never triggers a retrain**, which is a design rule: only a measured drop in matured-label performance does. Drift is the explanation logged next to that evidence. On the synthetic calm → volatile shift, ADWIN flags the change within 300 ticks and stays quiet on two hours of calm data (tested).
