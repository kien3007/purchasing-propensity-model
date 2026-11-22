# Rolling-Origin Backtest Report

Expanding-window backtest over 7 test cutoffs. Each fold retrains every model using only
cutoffs whose label windows end before the test cutoff (train: 200…T−60, early-stopping val: T−30).
`Frequency_Rate_60d` is a naive reference rule: the training-set purchase rate for households with the same
`baskets_count_60d`.

## ROC-AUC per fold

| Test cutoff | Train rows | Base rate | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 500 | 22,500 | 68.1% | 0.5948 | 0.8525 | 0.8625 | 0.8632 |
| 530 | 25,000 | 68.0% | 0.6053 | 0.8492 | 0.8645 | 0.8667 |
| 560 | 27,500 | 69.7% | 0.6100 | 0.8619 | 0.8784 | 0.8797 |
| 590 | 30,000 | 69.6% | 0.5987 | 0.8470 | 0.8600 | 0.8635 |
| 620 | 32,500 | 69.5% | 0.6089 | 0.8580 | 0.8661 | 0.8709 |
| 650 | 35,000 | 70.0% | 0.6010 | 0.8473 | 0.8474 | 0.8513 |
| 680 | 37,500 | 70.2% | 0.6109 | 0.8506 | 0.8620 | 0.8697 |
| **Mean ± std** | | | **0.6042 ± 0.0062** | **0.8523 ± 0.0056** | **0.8630 ± 0.0092** | **0.8664 ± 0.0087** |

## Brier Skill Score per fold

| Test cutoff | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: |
| 500 | -0.352 | 0.341 | 0.365 | 0.350 |
| 530 | -0.353 | 0.339 | 0.367 | 0.354 |
| 560 | -0.386 | 0.364 | 0.396 | 0.399 |
| 590 | -0.407 | 0.325 | 0.346 | 0.355 |
| 620 | -0.387 | 0.350 | 0.363 | 0.375 |
| 650 | -0.409 | 0.324 | 0.320 | 0.326 |
| 680 | -0.391 | 0.338 | 0.355 | 0.368 |
| **Mean ± std** | **-0.384 ± 0.023** | **0.340 ± 0.014** | **0.359 ± 0.023** | **0.361 ± 0.023** |

## LightGBM vs alternatives (ROC-AUC, paired bootstrap within each fold)

| Comparison | Folds where LightGBM is better | Mean difference | Folds with 95% CI excluding 0 |
| :--- | :---: | :---: | :---: |
| LightGBM − Frequency_Rate_60d | 7 / 7 | +0.0141 | 6 / 7 |
| LightGBM − Logistic_Regression | 7 / 7 | +0.0035 | 3 / 7 |

### Per-fold paired differences

| Test cutoff | Comparison | Δ ROC-AUC | 95% CI | p-value |
| :---: | :--- | :---: | :---: | :---: |
| 500 | LightGBM − Frequency_Rate_60d | +0.0108 | [+0.0045, +0.0177] | 0.000 |
| 530 | LightGBM − Frequency_Rate_60d | +0.0176 | [+0.0117, +0.0237] | 0.000 |
| 560 | LightGBM − Frequency_Rate_60d | +0.0179 | [+0.0116, +0.0237] | 0.000 |
| 590 | LightGBM − Frequency_Rate_60d | +0.0164 | [+0.0095, +0.0234] | 0.000 |
| 620 | LightGBM − Frequency_Rate_60d | +0.0129 | [+0.0071, +0.0195] | 0.000 |
| 650 | LightGBM − Frequency_Rate_60d | +0.0040 | [-0.0032, +0.0109] | 0.280 |
| 680 | LightGBM − Frequency_Rate_60d | +0.0191 | [+0.0118, +0.0262] | 0.000 |
| 500 | LightGBM − Logistic_Regression | +0.0008 | [-0.0030, +0.0045] | 0.716 |
| 530 | LightGBM − Logistic_Regression | +0.0023 | [-0.0012, +0.0057] | 0.208 |
| 560 | LightGBM − Logistic_Regression | +0.0013 | [-0.0019, +0.0042] | 0.380 |
| 590 | LightGBM − Logistic_Regression | +0.0035 | [-0.0004, +0.0074] | 0.060 |
| 620 | LightGBM − Logistic_Regression | +0.0048 | [+0.0014, +0.0084] | 0.004 |
| 650 | LightGBM − Logistic_Regression | +0.0039 | [+0.0001, +0.0077] | 0.048 |
| 680 | LightGBM − Logistic_Regression | +0.0077 | [+0.0034, +0.0115] | 0.000 |
