# Rolling-Origin Backtest Report

Expanding-window backtest over 4 test cutoffs. Each fold retrains every model using only
cutoffs on the 7-day grid whose label windows end no later than the next set's first cutoff
(train: 200, 207, …, T−14; early-stopping val: T−7; test: T). Models use the 186 selected features.
Baselines, simplest first: `Base_Rate` (training purchase rate for everyone, no skill), `Persistence_7d`
(training purchase rate of households that did / did not shop in the last 7 days), `Heuristic_Rule`
(on-rhythm rule on urgency_ratio), `Frequency_Rate_60d` (training purchase rate for households with the same
`baskets_count_60d`), Logistic Regression on the selected features.

## ROC-AUC per fold

| Test cutoff | Train rows | Base rate | Base_Rate | Persistence_7d | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 508 | 107,500 | 52.6% | 0.5000 | 0.7045 | 0.6606 | 0.8372 | 0.8515 | 0.8521 |
| 536 | 117,500 | 51.6% | 0.5000 | 0.6959 | 0.6601 | 0.8310 | 0.8460 | 0.8502 |
| 564 | 127,500 | 55.3% | 0.5000 | 0.6990 | 0.6512 | 0.8320 | 0.8468 | 0.8513 |
| 592 | 137,500 | 54.4% | 0.5000 | 0.6887 | 0.6575 | 0.8106 | 0.8256 | 0.8289 |
| **Mean ± std** | | | **0.5000 ± 0.0000** | **0.6970 ± 0.0066** | **0.6574 ± 0.0043** | **0.8277 ± 0.0117** | **0.8425 ± 0.0115** | **0.8456 ± 0.0112** |

## Brier Skill Score per fold

| Test cutoff | Base_Rate | Persistence_7d | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 508 | -0.000 | 0.167 | -0.051 | 0.340 | 0.368 | 0.370 |
| 536 | -0.001 | 0.153 | -0.058 | 0.327 | 0.354 | 0.366 |
| 564 | -0.002 | 0.156 | -0.100 | 0.327 | 0.357 | 0.365 |
| 592 | -0.001 | 0.143 | -0.066 | 0.287 | 0.315 | 0.320 |
| **Mean ± std** | **-0.001 ± 0.001** | **0.155 ± 0.010** | **-0.069 ± 0.022** | **0.320 ± 0.023** | **0.348 ± 0.023** | **0.355 ± 0.023** |

## LightGBM vs alternatives (ROC-AUC, paired bootstrap within each fold)

| Comparison | Folds where LightGBM is better | Mean difference | Folds with 95% CI excluding 0 |
| :--- | :---: | :---: | :---: |
| LightGBM − Frequency_Rate_60d | 4 / 4 | +0.0179 | 4 / 4 |
| LightGBM − Heuristic_Rule | 4 / 4 | +0.1882 | 4 / 4 |
| LightGBM − Logistic_Regression | 4 / 4 | +0.0031 | 3 / 4 |
| LightGBM − Persistence_7d | 4 / 4 | +0.1486 | 4 / 4 |

### Per-fold paired differences

| Test cutoff | Comparison | Δ ROC-AUC | 95% CI | p-value |
| :---: | :--- | :---: | :---: | :---: |
| 508 | LightGBM − Frequency_Rate_60d | +0.0149 | [+0.0089, +0.0205] | 0.000 |
| 536 | LightGBM − Frequency_Rate_60d | +0.0192 | [+0.0129, +0.0257] | 0.000 |
| 564 | LightGBM − Frequency_Rate_60d | +0.0194 | [+0.0134, +0.0250] | 0.000 |
| 592 | LightGBM − Frequency_Rate_60d | +0.0183 | [+0.0110, +0.0253] | 0.000 |
| 508 | LightGBM − Heuristic_Rule | +0.1915 | [+0.1707, +0.2114] | 0.000 |
| 536 | LightGBM − Heuristic_Rule | +0.1900 | [+0.1656, +0.2118] | 0.000 |
| 564 | LightGBM − Heuristic_Rule | +0.2002 | [+0.1798, +0.2227] | 0.000 |
| 592 | LightGBM − Heuristic_Rule | +0.1713 | [+0.1511, +0.1933] | 0.000 |
| 508 | LightGBM − Logistic_Regression | +0.0006 | [-0.0018, +0.0030] | 0.568 |
| 536 | LightGBM − Logistic_Regression | +0.0042 | [+0.0013, +0.0068] | 0.004 |
| 564 | LightGBM − Logistic_Regression | +0.0045 | [+0.0022, +0.0072] | 0.000 |
| 592 | LightGBM − Logistic_Regression | +0.0032 | [+0.0005, +0.0057] | 0.024 |
| 508 | LightGBM − Persistence_7d | +0.1476 | [+0.1312, +0.1645] | 0.000 |
| 536 | LightGBM − Persistence_7d | +0.1543 | [+0.1374, +0.1697] | 0.000 |
| 564 | LightGBM − Persistence_7d | +0.1523 | [+0.1362, +0.1702] | 0.000 |
| 592 | LightGBM − Persistence_7d | +0.1402 | [+0.1244, +0.1584] | 0.000 |
