# Model evaluation results

> **PRELIMINARY:** 71.8 hours of data (under 14 days). Rankings can change with more data and more market regimes.

Generated 2026-11-30T10:12:57+00:00 · 257,380 rows · stress share 0.01 · 4 walk-forward folds (minimum 6.0 h training, 60 s embargo).

**Summary** (mean ± std over scored folds). The 1% FPR operating point is an *oracle* threshold chosen on the test fold: it compares ranking, not an achievable live setting.

| Model | AP | Lift | Brier | Recall @1% FPR | Episodes caught @1% FPR | p99 ms |
|---|---|---|---|---|---|---|
| base_rate | 0.041 ± 0.027 | 1.000 ± 0.000 | 0.040 ± 0.025 | – | – | – |
| persistence_offline | 0.074 ± 0.027 | 2.304 ± 1.032 | 0.266 ± 0.003 | 0.067 ± 0.025 | 0.587 ± 0.065 | – |
| autoencoder_v1 | 0.106 ± 0.067 | 2.593 ± 1.392 | 0.342 ± 0.068 | 0.058 ± 0.049 | 0.282 ± 0.175 | 0.53 |
| copod_v1 | 0.118 ± 0.097 | 2.893 ± 2.421 | 0.365 ± 0.028 | 0.080 ± 0.080 | 0.261 ± 0.162 | 0.66 |
| ecod_v1 | 0.115 ± 0.103 | 2.785 ± 2.581 | 0.381 ± 0.036 | 0.074 ± 0.089 | 0.247 ± 0.184 | 0.67 |
| gbm_v1 | 0.073 ± 0.035 | 1.937 ± 0.492 | 0.042 ± 0.026 | 0.053 ± 0.018 | 0.165 ± 0.053 | 2.31 |
| gbm_v2 | 0.054 ± 0.035 | 1.300 ± 0.228 | 0.039 ± 0.025 | 0.014 ± 0.000 (2/4) | 0.052 ± 0.020 (2/4) | 3.67 |
| gbm_v3 | 0.101 ± 0.057 | 2.691 ± 1.296 | 0.039 ± 0.025 | 0.062 ± 0.047 | 0.166 ± 0.124 | 2.17 |
| hst_v1 | 0.079 ± 0.048 | 1.905 ± 0.894 | 0.168 ± 0.086 | 0.041 ± 0.028 | 0.291 ± 0.140 | 0.67 |
| iforest_v1 | 0.118 ± 0.090 | 2.889 ± 2.189 | 0.334 ± 0.055 | 0.072 ± 0.073 | 0.286 ± 0.152 | 3.42 |
| lgbm_v1 | 0.054 ± 0.037 | 1.295 ± 0.253 | 0.039 ± 0.025 | 0.015 ± 0.004 (2/4) | 0.067 ± 0.005 (2/4) | 1.17 |
| lgbm_v2 | 0.108 ± 0.066 | 2.767 ± 1.468 | 0.038 ± 0.024 | 0.065 ± 0.048 | 0.180 ± 0.141 | 1.04 |
| logit_v1 | 0.071 ± 0.050 | 1.627 ± 0.481 | 0.039 ± 0.024 | 0.015 ± 0.011 (2/4) | 0.078 ± 0.015 (2/4) | 0.89 |
| logit_v2 | 0.129 ± 0.090 | 3.332 ± 2.183 | 0.038 ± 0.024 | 0.095 ± 0.073 | 0.259 ± 0.164 | 0.83 |
| persistence_v1 | 0.049 ± 0.026 | 1.317 ± 0.179 | 0.286 ± 0.006 | 0.028 ± 0.008 | 0.223 ± 0.058 | 0.84 |
| zscore_v1 | 0.096 ± 0.073 | 2.355 ± 1.660 | 0.320 ± 0.026 | 0.061 ± 0.070 | 0.254 ± 0.174 | 0.60 |

## Fold 0: test 2026-11-27 16:13 → 2026-11-28 08:39 UTC
Thresholds fitted on training data: depth_fraction 0.3293, spread rule off. Test: 58,367 usable rows, 1678 positives, 80 stress episodes.

- The spread rule contributes almost nothing; depth depletion carries the label.
- Persistence baseline AP is 1.83x the prevalence. A model must beat that, not chance.

| Model | AP | Lift | ROC-AUC | Brier | @alert P / R / FA per h | @1% FPR (oracle) recall / caught / median lead s | Calibrated |
|---|---|---|---|---|---|---|---|
| base_rate | 0.029 | 1.00 | 0.500 | 0.0280 | – / 0.00 / 0.0 | – / – / – | – |
| persistence_offline | 0.052 | 1.83 | 0.568 | 0.2674 | 0.03 / 0.58 / 1759.5 | 0.06 / 0.57 / 13 | – |
| autoencoder_v1 | 0.070 | 2.43 | 0.668 | 0.2778 | 0.04 / 0.65 / 1412.8 | 0.05 / 0.36 / 16 | unsupervised |
| copod_v1 | 0.049 | 1.71 | 0.563 | 0.3564 | 0.03 / 0.72 / 2295.0 | 0.05 / 0.26 / 16 | unsupervised |
| ecod_v1 | 0.028 | 0.96 | 0.478 | 0.4288 | 0.03 / 0.75 / 2550.6 | 0.02 / 0.14 / 22 | unsupervised |
| gbm_v1 | 0.078 | 2.72 | 0.663 | 0.0288 | 0.00 / 0.00 / 0.4 | 0.08 / 0.21 / 20 | – |
| gbm_v2 | 0.032 | 1.11 | 0.542 | 0.0282 | – / 0.00 / 0.0 | – / – / – | yes |
| gbm_v3 | 0.078 | 2.73 | 0.621 | 0.0286 | 0.00 / 0.00 / 0.3 | 0.05 / 0.14 / 20 | no |
| hst_v1 | 0.053 | 1.84 | 0.606 | 0.1051 | 0.06 / 0.24 / 358.9 | 0.05 / 0.38 / 15 | unsupervised |
| iforest_v1 | 0.057 | 1.99 | 0.650 | 0.3173 | 0.04 / 0.70 / 1797.5 | 0.04 / 0.31 / 16 | unsupervised |
| lgbm_v1 | 0.028 | 0.98 | 0.488 | 0.0281 | – / 0.00 / 0.0 | – / – / – | yes |
| lgbm_v2 | 0.078 | 2.70 | 0.605 | 0.0286 | 0.00 / 0.00 / 0.8 | 0.06 / 0.16 / 18 | no |
| logit_v1 | 0.034 | 1.17 | 0.574 | 0.0281 | – / 0.00 / 0.0 | – / – / – | yes |
| logit_v2 | 0.082 | 2.84 | 0.669 | 0.0289 | 0.00 / 0.00 / 4.6 | 0.10 / 0.21 / 27 | no |
| persistence_v1 | 0.040 | 1.40 | 0.532 | 0.2792 | 0.03 / 0.54 / 1720.1 | 0.04 / 0.30 / 15 | no |
| zscore_v1 | 0.038 | 1.32 | 0.544 | 0.3109 | 0.03 / 0.57 / 1785.4 | 0.03 / 0.33 / 20 | unsupervised |

## Fold 1: test 2026-11-28 08:39 → 2026-11-29 01:06 UTC
Thresholds fitted on training data: depth_fraction 0.3319, spread rule off. Test: 58,590 usable rows, 750 positives, 32 stress episodes.

- NO-GO for training: only 32 stress episodes; aim for a few hundred.
- The spread rule contributes almost nothing; depth depletion carries the label.
- Persistence baseline AP is 4.05x the prevalence. A model must beat that, not chance.

| Model | AP | Lift | ROC-AUC | Brier | @alert P / R / FA per h | @1% FPR (oracle) recall / caught / median lead s | Calibrated |
|---|---|---|---|---|---|---|---|
| base_rate | 0.013 | 1.00 | 0.500 | 0.0129 | – / 0.00 / 0.0 | – / – / – | – |
| persistence_offline | 0.052 | 4.05 | 0.659 | 0.2628 | 0.02 / 0.67 / 1749.1 | 0.11 / 0.69 / 15 | – |
| autoencoder_v1 | 0.016 | 1.24 | 0.596 | 0.2830 | 0.02 / 0.53 / 1399.6 | 0.01 / 0.06 / 19 | unsupervised |
| copod_v1 | 0.014 | 1.11 | 0.529 | 0.3273 | 0.01 / 0.60 / 1979.3 | 0.01 / 0.09 / 27 | unsupervised |
| ecod_v1 | 0.016 | 1.24 | 0.578 | 0.3312 | 0.02 / 0.69 / 2013.1 | 0.01 / 0.12 / 8 | unsupervised |
| gbm_v1 | 0.021 | 1.67 | 0.575 | 0.0128 | 0.20 / 0.00 / 0.2 | 0.05 / 0.12 / 24 | – |
| gbm_v2 | 0.015 | 1.17 | 0.561 | 0.0130 | – / 0.00 / 0.0 | 0.01 / 0.03 / 23 | yes |
| gbm_v3 | 0.023 | 1.83 | 0.607 | 0.0130 | – / 0.00 / 0.0 | 0.03 / 0.06 / 26 | yes |
| hst_v1 | 0.012 | 0.97 | 0.489 | 0.0682 | 0.01 / 0.06 / 230.4 | 0.01 / 0.09 / 24 | unsupervised |
| iforest_v1 | 0.015 | 1.14 | 0.554 | 0.2587 | 0.02 / 0.45 / 1321.4 | 0.01 / 0.12 / 10 | unsupervised |
| lgbm_v1 | 0.016 | 1.22 | 0.582 | 0.0128 | – / 0.00 / 0.0 | 0.01 / 0.06 / 18 | yes |
| lgbm_v2 | 0.019 | 1.51 | 0.615 | 0.0129 | – / 0.00 / 0.0 | 0.01 / 0.03 / 23 | yes |
| logit_v1 | 0.016 | 1.26 | 0.584 | 0.0131 | – / 0.00 / 0.0 | 0.00 / 0.06 / 18 | yes |
| logit_v2 | 0.022 | 1.69 | 0.646 | 0.0130 | – / 0.00 / 0.0 | 0.02 / 0.16 / 17 | yes |
| persistence_v1 | 0.020 | 1.54 | 0.588 | 0.2824 | 0.02 / 0.66 / 1749.6 | 0.02 / 0.16 / 18 | no |
| zscore_v1 | 0.017 | 1.30 | 0.614 | 0.2890 | 0.02 / 0.65 / 1672.2 | 0.00 / 0.03 / 30 | unsupervised |

## Fold 2: test 2026-11-29 01:06 → 2026-11-29 17:33 UTC
Thresholds fitted on training data: depth_fraction 0.3486, spread rule off. Test: 58,418 usable rows, 2187 positives, 117 stress episodes.

- The spread rule contributes almost nothing; depth depletion carries the label.
- Persistence baseline AP is 1.96x the prevalence. A model must beat that, not chance.

| Model | AP | Lift | ROC-AUC | Brier | @alert P / R / FA per h | @1% FPR (oracle) recall / caught / median lead s | Calibrated |
|---|---|---|---|---|---|---|---|
| base_rate | 0.037 | 1.00 | 0.500 | 0.0361 | – / 0.00 / 0.0 | – / – / – | – |
| persistence_offline | 0.073 | 1.96 | 0.566 | 0.2625 | 0.04 / 0.56 / 1697.5 | 0.07 / 0.58 / 12 | – |
| autoencoder_v1 | 0.183 | 4.89 | 0.722 | 0.3619 | 0.05 / 0.79 / 1863.0 | 0.14 / 0.52 / 10 | unsupervised |
| copod_v1 | 0.265 | 7.07 | 0.740 | 0.3702 | 0.05 / 0.83 / 2032.8 | 0.22 / 0.52 / 13 | unsupervised |
| ecod_v1 | 0.271 | 7.23 | 0.737 | 0.3698 | 0.05 / 0.84 / 2103.4 | 0.23 / 0.56 / 12 | unsupervised |
| gbm_v1 | 0.073 | 1.94 | 0.649 | 0.0414 | 0.19 / 0.06 / 33.4 | 0.06 / 0.22 / 9 | – |
| gbm_v2 | 0.063 | 1.69 | 0.644 | 0.0360 | – / 0.00 / 0.0 | – / – / – | yes |
| gbm_v3 | 0.179 | 4.78 | 0.689 | 0.0357 | – / 0.00 / 0.0 | 0.14 / 0.38 / 11 | yes |
| hst_v1 | 0.126 | 3.36 | 0.724 | 0.2186 | 0.07 / 0.71 / 1324.6 | 0.08 / 0.46 / 16 | unsupervised |
| iforest_v1 | 0.249 | 6.64 | 0.742 | 0.3505 | 0.06 / 0.81 / 1852.3 | 0.20 / 0.52 / 11 | unsupervised |
| lgbm_v1 | 0.063 | 1.68 | 0.647 | 0.0361 | – / 0.00 / 0.0 | – / – / – | yes |
| lgbm_v2 | 0.194 | 5.18 | 0.732 | 0.0343 | – / 0.00 / 0.0 | 0.14 / 0.41 / 9 | yes |
| logit_v1 | 0.089 | 2.39 | 0.719 | 0.0355 | – / 0.00 / 0.0 | – / – / – | yes |
| logit_v2 | 0.263 | 7.03 | 0.735 | 0.0324 | 0.93 / 0.08 / 0.9 | 0.21 / 0.54 / 10 | yes |
| persistence_v1 | 0.048 | 1.27 | 0.508 | 0.2874 | 0.04 / 0.52 / 1720.3 | 0.03 / 0.26 / 14 | no |
| zscore_v1 | 0.196 | 5.22 | 0.723 | 0.3192 | 0.06 / 0.77 / 1741.1 | 0.18 / 0.50 / 11 | unsupervised |

## Fold 3: test 2026-11-29 17:33 → 2026-11-30 10:00 UTC
Thresholds fitted on training data: depth_fraction 0.3463, spread rule off. Test: 57,732 usable rows, 4934 positives, 236 stress episodes.

- The spread rule contributes almost nothing; depth depletion carries the label.
- Persistence baseline AP is 1.38x the prevalence. A model must beat that, not chance.

| Model | AP | Lift | ROC-AUC | Brier | @alert P / R / FA per h | @1% FPR (oracle) recall / caught / median lead s | Calibrated |
|---|---|---|---|---|---|---|---|
| base_rate | 0.085 | 1.00 | 0.500 | 0.0811 | – / 0.00 / 0.0 | – / – / – | – |
| persistence_offline | 0.118 | 1.38 | 0.543 | 0.2706 | 0.09 / 0.54 / 1564.5 | 0.04 / 0.50 / 12 | – |
| autoencoder_v1 | 0.155 | 1.82 | 0.655 | 0.4443 | 0.10 / 0.86 / 2279.5 | 0.03 / 0.18 / 19 | unsupervised |
| copod_v1 | 0.144 | 1.69 | 0.633 | 0.4051 | 0.10 / 0.84 / 2193.4 | 0.04 / 0.17 / 21 | unsupervised |
| ecod_v1 | 0.146 | 1.71 | 0.633 | 0.3951 | 0.10 / 0.81 / 2125.5 | 0.04 / 0.16 / 19 | unsupervised |
| gbm_v1 | 0.120 | 1.41 | 0.589 | 0.0840 | 0.21 / 0.03 / 31.1 | 0.03 / 0.10 / 16 | – |
| gbm_v2 | 0.106 | 1.24 | 0.574 | 0.0805 | 0.15 / 0.01 / 10.8 | 0.01 / 0.07 / 15 | yes |
| gbm_v3 | 0.122 | 1.42 | 0.593 | 0.0798 | 0.12 / 0.00 / 8.5 | 0.03 / 0.09 / 18 | yes |
| hst_v1 | 0.125 | 1.46 | 0.590 | 0.2819 | 0.11 / 0.58 / 1449.2 | 0.03 / 0.23 / 16 | unsupervised |
| iforest_v1 | 0.153 | 1.78 | 0.643 | 0.4103 | 0.10 / 0.83 / 2149.3 | 0.04 / 0.19 / 18 | unsupervised |
| lgbm_v1 | 0.111 | 1.30 | 0.603 | 0.0795 | 0.00 / 0.00 / 1.7 | 0.02 / 0.07 / 20 | yes |
| lgbm_v2 | 0.143 | 1.67 | 0.635 | 0.0780 | 0.16 / 0.00 / 3.6 | 0.04 / 0.11 / 17 | yes |
| logit_v1 | 0.144 | 1.68 | 0.617 | 0.0790 | 0.33 / 0.02 / 14.0 | 0.03 / 0.09 / 16 | yes |
| logit_v2 | 0.151 | 1.77 | 0.615 | 0.0780 | 0.45 / 0.02 / 8.4 | 0.05 / 0.13 / 16 | yes |
| persistence_v1 | 0.090 | 1.05 | 0.495 | 0.2952 | 0.08 / 0.50 / 1619.7 | 0.02 / 0.18 / 16 | no |
| zscore_v1 | 0.135 | 1.58 | 0.617 | 0.3619 | 0.11 / 0.74 / 1887.9 | 0.03 / 0.17 / 19 | unsupervised |
