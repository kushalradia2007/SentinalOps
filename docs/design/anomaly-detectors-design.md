# Design: anomaly detectors and drift monitoring (chunks 27, 28, 29)

Date: 2026-11-30. Status: approved (option A).

## Intent

Compare unsupervised anomaly detection with the supervised stress forecasters, on the same data and folds, and monitor the live stream for drift. Detectors plug in through the existing model slot, so they are evaluated, tracked in MLflow and servable like any model.

## Approaches

- **A (chosen): detectors as model packages.** `fit` ignores labels (the autoencoder trains on calm ticks only), and `predict_proba` returns the anomaly score through a smooth monotone map to (0, 1) fitted on training scores (a logistic of the robust z-score, never clipped). This reuses `evaluate`, MLflow, serving and healing unchanged.
- **B: a separate `Detector` framework with its own evaluation.** Rejected: it duplicates the harness, and detectors couldn't be served.

## Design

- **`models/common/detector_v1.py` (frozen):**
  - the `Detector` protocol: `fit(X: ndarray) -> self`, `score(X: ndarray) -> ndarray` (higher = more anomalous);
  - `DetectorModel(detector, feature_names, columns)`: the model contract (`predict_proba`, `feature_names_in_`, `classes_`). It selects the input columns, converts to float64 once, and maps scores through `ScoreMap`;
  - `ScoreMap`: fits the median and IQR of the *training* scores, `p = sigmoid((s - median) / scale)`;
  - `fit_detector(detector, train, cfg, columns, calm_only=False)`.
- **Packages (frozen):**
  - `zscore_v1`: the mean absolute z-score of `rel_spread`, `depth_top5`, `depth_imbalance`, `depth_change_30s`, `trade_intensity_5s` and `realized_vol_30s` against training mean and std (the simple statistical baseline);
  - `iforest_v1`: scikit-learn `IsolationForest(n_estimators=200, max_samples=4096, random_state=seed)` on the 34 features;
  - `ecod_v1`, `copod_v1`: PyOD `ECOD` / `COPOD` on the 34 features;
  - `autoencoder_v1`: a PyTorch MLP, input → 16 → 8 → 16 → input (bottleneck about ¼ of the input width), trained on standardised **calm** ticks (`label == 0`). Adam, MSE, batch 512, at most 30 epochs, early stopping (patience 3) on the newest 15% of the training rows, CPU, `torch.set_num_threads(fit threads)` for training and 1 thread for inference. Score = reconstruction MSE. The weights are stored as a NumPy state dict, so the model loads where torch is installed and nothing heavier is pickled;
  - `hst_v1`: River `HalfSpaceTrees(n_trees=25, height=8, window_size=250, seed)` on 8 key features, min-max scaled with training ranges (clipped to [0, 1]). It learns one tick at a time on at most the newest 20,000 training rows; `score_one` is the score.
- **Drift (`src/sentinalops/live/drift.py`):** `DriftMonitor(cfg)` keeps one River `ADWIN(delta=0.002)` per `drift_watch` feature and one for the champion's probability stream.
  - `update(features, probability) -> list[str]` returns what drifted at this tick;
  - the live pipeline's features worker feeds it, and the health line reports a drift count per stream and the last drift time;
  - the heal service logs recent drift as supporting evidence on each cycle. It **never triggers a retrain**, per the design rule.
- **Dependencies:** an `[anomaly]` extra (`pyod>=2`, `river>=0.21`, `torch>=2.2`), with torch from the CPU index in CI (`--extra-index-url https://download.pytorch.org/whl/cpu`) and in `setup.sh`. The core package imports without them; the detector packages import their library when fitted. A missing library gives a clear message.

## Tests

- Every detector satisfies the contract and loads in `ChampionModel`, with p99 latency under 25 ms.
- Detectors flag injected anomalies: rows with depth collapsed by 80% score higher than normal rows (AP well above base rate on a synthetic mix).
- `ScoreMap` is strictly monotone with no clipping beyond the training range.
- The autoencoder trains on calm ticks only, and its loss decreases.
- ADWIN flags the calm → volatile shift in `heal_sim.market` within 300 ticks of the change, and raises no flag on 2 hours of calm.
- `evaluate` runs every detector next to the forecasters.
- The live pipeline reports drift in its health line.

## Left to the builder

The exact HST feature list, how torch is seeded, and table layout.
