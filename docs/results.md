# Model evaluation results

> **PRELIMINARY:** 28.8 hours of data (under 14 days). Rankings can change with more data and more market regimes.

Generated 2026-11-28T15:24:17+00:00 · 103,004 rows · stress share 0.01 · 4 walk-forward folds (minimum 6.0 h training, 60 s embargo).

**Summary** (mean ± std over scored folds). The 1% FPR operating point is an *oracle* threshold chosen on the test fold: it compares ranking, not an achievable live setting.

| Model | AP | Lift | Brier | Recall @1% FPR | Episodes caught @1% FPR | p99 ms |
|---|---|---|---|---|---|---|
| base_rate | 0.024 ± 0.007 | 1.000 ± 0.000 | 0.024 ± 0.007 | – | – | – |
| persistence_offline | 0.061 ± 0.012 | 3.078 ± 1.891 | 0.266 ± 0.003 | 0.082 ± 0.041 | 0.646 ± 0.086 | – |
| gbm_v1 | 0.080 ± 0.048 | 3.219 ± 1.267 | 0.025 ± 0.008 | 0.077 ± 0.059 | 0.237 ± 0.108 | 3.50 |
| gbm_v2 | 0.035 ± 0.012 | 1.470 ± 0.379 | 0.024 ± 0.007 | 0.000 ± 0.000 (1/4) | 0.000 ± 0.000 (1/4) | 5.57 |
| gbm_v3 | 0.086 ± 0.060 | 3.274 ± 1.681 | 0.024 ± 0.007 | 0.077 ± 0.040 | 0.165 ± 0.079 | 3.30 |
| lgbm_v1 | 0.036 ± 0.015 | 1.518 ± 0.585 | 0.024 ± 0.007 | 0.000 ± 0.000 (1/4) | 0.000 ± 0.000 (1/4) | 1.07 |
| lgbm_v2 | 0.085 ± 0.051 | 3.336 ± 1.419 | 0.024 ± 0.007 | 0.082 ± 0.033 | 0.169 ± 0.066 | 1.45 |
| logit_v1 | 0.038 ± 0.016 | 1.590 ± 0.605 | 0.024 ± 0.007 | 0.041 ± 0.041 (2/4) | 0.119 ± 0.119 (2/4) | 0.97 |
| logit_v2 | 0.078 ± 0.057 | 2.976 ± 1.659 | 0.024 ± 0.007 | 0.069 ± 0.047 | 0.236 ± 0.082 | 0.83 |
| persistence_v1 | 0.035 ± 0.011 | 1.470 ± 0.256 | 0.282 ± 0.004 | 0.034 ± 0.010 | 0.252 ± 0.141 | 0.54 |

## Fold 0: test 2026-11-27 16:13 → 2026-11-27 21:54 UTC
Thresholds fitted on training data: depth_fraction 0.3293, spread rule off. Test: 20,085 usable rows, 633 positives, 30 stress episodes.

- NO-GO for training: only 30 stress episodes; aim for a few hundred.
- The spread rule contributes almost nothing; depth depletion carries the label.
- More than half of all positives come from one hour: results will hinge on that burst.
- Persistence baseline AP is 1.44x the prevalence. A model must beat that, not chance.

| Model | AP | Lift | ROC-AUC | Brier | @alert P / R / FA per h | @1% FPR (oracle) recall / caught / median lead s | Calibrated |
|---|---|---|---|---|---|---|---|
| base_rate | 0.032 | 1.00 | 0.500 | 0.0307 | – / 0.00 / 0.0 | – / – / – | – |
| persistence_offline | 0.045 | 1.44 | 0.537 | 0.2698 | 0.03 / 0.55 / 1715.8 | 0.04 / 0.57 / 12 | – |
| gbm_v1 | 0.156 | 4.95 | 0.782 | 0.0315 | – / 0.00 / 0.0 | 0.16 / 0.37 / 20 | – |
| gbm_v2 | 0.037 | 1.17 | 0.565 | 0.0309 | – / 0.00 / 0.0 | – / – / – | yes |
| gbm_v3 | 0.180 | 5.70 | 0.732 | 0.0310 | – / 0.00 / 0.0 | 0.13 / 0.30 / 23 | no |
| lgbm_v1 | 0.029 | 0.93 | 0.463 | 0.0308 | – / 0.00 / 0.0 | – / – / – | yes |
| lgbm_v2 | 0.161 | 5.11 | 0.685 | 0.0308 | – / 0.00 / 0.0 | 0.12 / 0.27 / 20 | no |
| logit_v1 | 0.037 | 1.17 | 0.575 | 0.0307 | – / 0.00 / 0.0 | – / – / – | yes |
| logit_v2 | 0.167 | 5.28 | 0.752 | 0.0304 | – / 0.00 / 0.0 | 0.14 / 0.27 / 28 | no |
| persistence_v1 | 0.045 | 1.42 | 0.539 | 0.2811 | 0.03 / 0.54 / 1699.0 | 0.04 / 0.47 / 15 | no |

## Fold 1: test 2026-11-27 21:54 → 2026-11-28 03:36 UTC
Thresholds fitted on training data: depth_fraction 0.3212, spread rule off. Test: 20,327 usable rows, 466 positives, 21 stress episodes.

- NO-GO for training: only 21 stress episodes; aim for a few hundred.
- The spread rule contributes almost nothing; depth depletion carries the label.
- More than half of all positives come from one hour: results will hinge on that burst.
- Persistence baseline AP is 2.56x the prevalence. A model must beat that, not chance.

| Model | AP | Lift | ROC-AUC | Brier | @alert P / R / FA per h | @1% FPR (oracle) recall / caught / median lead s | Calibrated |
|---|---|---|---|---|---|---|---|
| base_rate | 0.023 | 1.00 | 0.500 | 0.0224 | – / 0.00 / 0.0 | – / – / – | – |
| persistence_offline | 0.059 | 2.56 | 0.606 | 0.2668 | 0.03 / 0.63 / 1785.0 | 0.08 / 0.67 / 13 | – |
| gbm_v1 | 0.085 | 3.70 | 0.766 | 0.0235 | 0.00 / 0.00 / 3.5 | 0.10 / 0.29 / 22 | – |
| gbm_v2 | 0.049 | 2.12 | 0.712 | 0.0224 | – / 0.00 / 0.0 | – / – / – | yes |
| gbm_v3 | 0.091 | 3.98 | 0.757 | 0.0225 | 0.00 / 0.00 / 3.5 | 0.10 / 0.14 / 30 | no |
| lgbm_v1 | 0.057 | 2.47 | 0.724 | 0.0224 | – / 0.00 / 0.0 | – / – / – | yes |
| lgbm_v2 | 0.099 | 4.33 | 0.780 | 0.0221 | 0.00 / 0.00 / 1.1 | 0.11 / 0.19 / 26 | no |
| logit_v1 | 0.060 | 2.62 | 0.715 | 0.0228 | 0.15 / 0.03 / 12.6 | 0.08 / 0.24 / 16 | yes |
| logit_v2 | 0.088 | 3.82 | 0.769 | 0.0237 | 0.00 / 0.00 / 9.1 | 0.09 / 0.24 / 23 | no |
| persistence_v1 | 0.044 | 1.90 | 0.550 | 0.2757 | 0.03 / 0.59 / 1726.0 | 0.05 / 0.29 / 10 | no |

## Fold 2: test 2026-11-28 03:36 → 2026-11-28 09:18 UTC
Thresholds fitted on training data: depth_fraction 0.3299, spread rule off. Test: 20,185 usable rows, 588 positives, 28 stress episodes.

- NO-GO for training: only 28 stress episodes; aim for a few hundred.
- The spread rule contributes almost nothing; depth depletion carries the label.
- More than half of all positives come from one hour: results will hinge on that burst.
- Persistence baseline AP is 2.04x the prevalence. A model must beat that, not chance.

| Model | AP | Lift | ROC-AUC | Brier | @alert P / R / FA per h | @1% FPR (oracle) recall / caught / median lead s | Calibrated |
|---|---|---|---|---|---|---|---|
| base_rate | 0.029 | 1.00 | 0.500 | 0.0283 | – / 0.00 / 0.0 | – / – / – | – |
| persistence_offline | 0.059 | 2.04 | 0.586 | 0.2631 | 0.03 / 0.56 / 1713.0 | 0.06 / 0.57 / 9 | – |
| gbm_v1 | 0.044 | 1.51 | 0.602 | 0.0315 | 0.00 / 0.00 / 15.4 | 0.01 / 0.07 / 21 | – |
| gbm_v2 | 0.039 | 1.33 | 0.586 | 0.0284 | – / 0.00 / 0.0 | – / – / – | yes |
| gbm_v3 | 0.054 | 1.85 | 0.607 | 0.0289 | 0.14 / 0.00 / 1.1 | 0.06 / 0.11 / 26 | no |
| lgbm_v1 | 0.043 | 1.48 | 0.630 | 0.0283 | – / 0.00 / 0.0 | – / – / – | yes |
| lgbm_v2 | 0.052 | 1.79 | 0.602 | 0.0289 | 0.00 / 0.00 / 0.7 | 0.06 / 0.11 / 19 | no |
| logit_v1 | 0.041 | 1.41 | 0.531 | 0.0302 | – / 0.00 / 0.0 | – / – / – | yes |
| logit_v2 | 0.040 | 1.38 | 0.551 | 0.0300 | 0.00 / 0.00 / 7.4 | 0.03 / 0.11 / 12 | no |
| persistence_v1 | 0.037 | 1.28 | 0.526 | 0.2860 | 0.03 / 0.53 / 1741.8 | 0.03 / 0.14 / 22 | no |

## Fold 3: test 2026-11-28 09:18 → 2026-11-28 15:00 UTC
Thresholds fitted on training data: depth_fraction 0.3337, spread rule off. Test: 20,363 usable rows, 259 positives, 9 stress episodes.

- NO-GO for training: only 9 stress episodes; aim for a few hundred.
- The spread rule contributes almost nothing; depth depletion carries the label.
- Persistence baseline AP is 6.28x the prevalence. A model must beat that, not chance.

| Model | AP | Lift | ROC-AUC | Brier | @alert P / R / FA per h | @1% FPR (oracle) recall / caught / median lead s | Calibrated |
|---|---|---|---|---|---|---|---|
| base_rate | 0.013 | 1.00 | 0.500 | 0.0128 | – / 0.00 / 0.0 | – / – / – | – |
| persistence_offline | 0.080 | 6.28 | 0.690 | 0.2638 | 0.02 / 0.73 / 1786.2 | 0.15 / 0.78 / 22 | – |
| gbm_v1 | 0.034 | 2.71 | 0.659 | 0.0126 | – / 0.00 / 0.0 | 0.04 / 0.22 / 14 | – |
| gbm_v2 | 0.016 | 1.26 | 0.599 | 0.0127 | – / 0.00 / 0.0 | 0.00 / 0.00 / – | yes |
| gbm_v3 | 0.020 | 1.57 | 0.607 | 0.0129 | – / 0.00 / 0.0 | 0.02 / 0.11 / 23 | yes |
| lgbm_v1 | 0.015 | 1.19 | 0.570 | 0.0128 | – / 0.00 / 0.0 | 0.00 / 0.00 / – | yes |
| lgbm_v2 | 0.027 | 2.11 | 0.612 | 0.0129 | – / 0.00 / 0.0 | 0.04 / 0.11 / 23 | yes |
| logit_v1 | 0.015 | 1.15 | 0.548 | 0.0130 | – / 0.00 / 0.0 | 0.00 / 0.00 / – | yes |
| logit_v2 | 0.018 | 1.42 | 0.543 | 0.0130 | – / 0.00 / 0.0 | 0.02 / 0.33 / 17 | yes |
| persistence_v1 | 0.016 | 1.28 | 0.528 | 0.2854 | 0.01 / 0.58 / 1785.3 | 0.02 / 0.11 / 8 | no |
