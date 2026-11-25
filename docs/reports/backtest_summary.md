# Rolling-Origin Backtest Report

Expanding-window backtest over 7 test cutoffs. Each fold retrains every model using only
cutoffs whose label windows end before the test cutoff (train: 200…T−60, early-stopping val: T−30).
`Frequency_Rate_60d` is a naive reference rule: the training-set purchase rate for households with the same
`baskets_count_60d`.

## ROC-AUC per fold

| Test cutoff | Train rows | Base rate | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 500 | 22,500 | 68.1% | 0.6355 | 0.8520 | 0.8618 | 0.8629 |
| 530 | 25,000 | 68.0% | 0.6479 | 0.8479 | 0.8645 | 0.8680 |
| 560 | 27,500 | 69.7% | 0.6534 | 0.8615 | 0.8786 | 0.8812 |
| 590 | 30,000 | 69.6% | 0.6375 | 0.8475 | 0.8603 | 0.8643 |
| 620 | 32,500 | 69.5% | 0.6480 | 0.8583 | 0.8666 | 0.8701 |
| 650 | 35,000 | 70.0% | 0.6415 | 0.8469 | 0.8477 | 0.8537 |
| 680 | 37,500 | 70.2% | 0.6468 | 0.8505 | 0.8621 | 0.8682 |
| **Mean ± std** | | | **0.6444 ± 0.0064** | **0.8521 ± 0.0057** | **0.8631 ± 0.0092** | **0.8669 ± 0.0083** |

## Brier Skill Score per fold

| Test cutoff | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: |
| 500 | -0.213 | 0.342 | 0.363 | 0.363 |
| 530 | -0.206 | 0.337 | 0.368 | 0.376 |
| 560 | -0.228 | 0.364 | 0.395 | 0.402 |
| 590 | -0.275 | 0.326 | 0.347 | 0.357 |
| 620 | -0.237 | 0.350 | 0.365 | 0.374 |
| 650 | -0.261 | 0.323 | 0.320 | 0.333 |
| 680 | -0.237 | 0.337 | 0.355 | 0.362 |
| **Mean ± std** | **-0.237 ± 0.025** | **0.340 ± 0.014** | **0.359 ± 0.023** | **0.367 ± 0.021** |

## LightGBM vs alternatives (ROC-AUC, paired bootstrap within each fold)

| Comparison | Folds where LightGBM is better | Mean difference | Folds with 95% CI excluding 0 |
| :--- | :---: | :---: | :---: |
| LightGBM − Frequency_Rate_60d | 7 / 7 | +0.0149 | 7 / 7 |
| LightGBM − Logistic_Regression | 7 / 7 | +0.0038 | 5 / 7 |

### Per-fold paired differences

| Test cutoff | Comparison | Δ ROC-AUC | 95% CI | p-value |
| :---: | :--- | :---: | :---: | :---: |
| 500 | LightGBM − Frequency_Rate_60d | +0.0110 | [+0.0051, +0.0173] | 0.000 |
| 530 | LightGBM − Frequency_Rate_60d | +0.0201 | [+0.0140, +0.0258] | 0.000 |
| 560 | LightGBM − Frequency_Rate_60d | +0.0197 | [+0.0133, +0.0253] | 0.000 |
| 590 | LightGBM − Frequency_Rate_60d | +0.0168 | [+0.0098, +0.0235] | 0.000 |
| 620 | LightGBM − Frequency_Rate_60d | +0.0118 | [+0.0057, +0.0182] | 0.000 |
| 650 | LightGBM − Frequency_Rate_60d | +0.0068 | [+0.0012, +0.0127] | 0.008 |
| 680 | LightGBM − Frequency_Rate_60d | +0.0178 | [+0.0116, +0.0239] | 0.000 |
| 500 | LightGBM − Logistic_Regression | +0.0011 | [-0.0019, +0.0042] | 0.472 |
| 530 | LightGBM − Logistic_Regression | +0.0035 | [+0.0001, +0.0064] | 0.048 |
| 560 | LightGBM − Logistic_Regression | +0.0026 | [-0.0006, +0.0058] | 0.088 |
| 590 | LightGBM − Logistic_Regression | +0.0040 | [+0.0007, +0.0073] | 0.020 |
| 620 | LightGBM − Logistic_Regression | +0.0034 | [+0.0002, +0.0069] | 0.040 |
| 650 | LightGBM − Logistic_Regression | +0.0061 | [+0.0024, +0.0101] | 0.000 |
| 680 | LightGBM − Logistic_Regression | +0.0062 | [+0.0021, +0.0100] | 0.004 |
