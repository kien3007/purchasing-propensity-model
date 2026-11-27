# Rolling-Origin Backtest Report

Expanding-window backtest over 7 test cutoffs. Each fold retrains every model using only
cutoffs on the 7-day grid whose label windows end no later than the next set's first cutoff
(train: 200, 207, …, T−14; early-stopping val: T−7; test: T). Models use the 87 selected features.
Baselines, simplest first: `Base_Rate` (training purchase rate for everyone, no skill), `Persistence_7d`
(training purchase rate of households that did / did not shop in the last 7 days), `Heuristic_Rule`
(on-rhythm rule on urgency_ratio), `Frequency_Rate_60d` (training purchase rate for households with the same
`baskets_count_60d`), Logistic Regression on the selected features.

## ROC-AUC per fold

| Test cutoff | Train rows | Base rate | Base_Rate | Persistence_7d | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 508 | 107,500 | 52.6% | 0.5000 | 0.7045 | 0.6606 | 0.8372 | 0.8506 | 0.8520 |
| 536 | 117,500 | 51.6% | 0.5000 | 0.6959 | 0.6601 | 0.8310 | 0.8452 | 0.8497 |
| 564 | 127,500 | 55.3% | 0.5000 | 0.6990 | 0.6512 | 0.8320 | 0.8474 | 0.8476 |
| 592 | 137,500 | 54.4% | 0.5000 | 0.6887 | 0.6575 | 0.8106 | 0.8253 | 0.8276 |
| 620 | 147,500 | 54.0% | 0.5000 | 0.7068 | 0.6652 | 0.8285 | 0.8385 | 0.8384 |
| 648 | 157,500 | 54.8% | 0.5000 | 0.6881 | 0.6693 | 0.8233 | 0.8346 | 0.8356 |
| 676 | 167,500 | 54.3% | 0.5000 | 0.6928 | 0.6583 | 0.8215 | 0.8390 | 0.8403 |
| **Mean ± std** | | | **0.5000 ± 0.0000** | **0.6965 ± 0.0073** | **0.6603 ± 0.0058** | **0.8263 ± 0.0087** | **0.8401 ± 0.0086** | **0.8416 ± 0.0087** |

## Brier Skill Score per fold

| Test cutoff | Base_Rate | Persistence_7d | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 508 | -0.000 | 0.167 | -0.051 | 0.340 | 0.367 | 0.370 |
| 536 | -0.001 | 0.153 | -0.058 | 0.327 | 0.354 | 0.365 |
| 564 | -0.002 | 0.156 | -0.100 | 0.327 | 0.356 | 0.357 |
| 592 | -0.001 | 0.143 | -0.066 | 0.287 | 0.314 | 0.317 |
| 620 | -0.000 | 0.170 | -0.057 | 0.323 | 0.342 | 0.342 |
| 648 | -0.001 | 0.136 | -0.079 | 0.312 | 0.332 | 0.333 |
| 676 | -0.001 | 0.147 | -0.080 | 0.310 | 0.343 | 0.346 |
| **Mean ± std** | **-0.001 ± 0.001** | **0.153 ± 0.012** | **-0.070 ± 0.017** | **0.318 ± 0.017** | **0.344 ± 0.017** | **0.347 ± 0.019** |

## LightGBM vs alternatives (ROC-AUC, paired bootstrap within each fold)

| Comparison | Folds where LightGBM is better | Mean difference | Folds with 95% CI excluding 0 |
| :--- | :---: | :---: | :---: |
| LightGBM − Frequency_Rate_60d | 7 / 7 | +0.0153 | 7 / 7 |
| LightGBM − Heuristic_Rule | 7 / 7 | +0.1813 | 7 / 7 |
| LightGBM − Logistic_Regression | 6 / 7 | +0.0015 | 1 / 7 |
| LightGBM − Persistence_7d | 7 / 7 | +0.1451 | 7 / 7 |

### Per-fold paired differences

| Test cutoff | Comparison | Δ ROC-AUC | 95% CI | p-value |
| :---: | :--- | :---: | :---: | :---: |
| 508 | LightGBM − Frequency_Rate_60d | +0.0149 | [+0.0092, +0.0206] | 0.000 |
| 536 | LightGBM − Frequency_Rate_60d | +0.0188 | [+0.0121, +0.0251] | 0.000 |
| 564 | LightGBM − Frequency_Rate_60d | +0.0156 | [+0.0098, +0.0206] | 0.000 |
| 592 | LightGBM − Frequency_Rate_60d | +0.0170 | [+0.0101, +0.0236] | 0.000 |
| 620 | LightGBM − Frequency_Rate_60d | +0.0099 | [+0.0043, +0.0153] | 0.000 |
| 648 | LightGBM − Frequency_Rate_60d | +0.0123 | [+0.0072, +0.0176] | 0.000 |
| 676 | LightGBM − Frequency_Rate_60d | +0.0188 | [+0.0123, +0.0254] | 0.000 |
| 508 | LightGBM − Heuristic_Rule | +0.1914 | [+0.1710, +0.2110] | 0.000 |
| 536 | LightGBM − Heuristic_Rule | +0.1896 | [+0.1654, +0.2113] | 0.000 |
| 564 | LightGBM − Heuristic_Rule | +0.1964 | [+0.1765, +0.2184] | 0.000 |
| 592 | LightGBM − Heuristic_Rule | +0.1701 | [+0.1499, +0.1913] | 0.000 |
| 620 | LightGBM − Heuristic_Rule | +0.1732 | [+0.1522, +0.1945] | 0.000 |
| 648 | LightGBM − Heuristic_Rule | +0.1663 | [+0.1474, +0.1857] | 0.000 |
| 676 | LightGBM − Heuristic_Rule | +0.1821 | [+0.1610, +0.2049] | 0.000 |
| 508 | LightGBM − Logistic_Regression | +0.0015 | [-0.0010, +0.0037] | 0.184 |
| 536 | LightGBM − Logistic_Regression | +0.0046 | [+0.0023, +0.0069] | 0.000 |
| 564 | LightGBM − Logistic_Regression | +0.0002 | [-0.0021, +0.0024] | 0.828 |
| 592 | LightGBM − Logistic_Regression | +0.0022 | [-0.0002, +0.0048] | 0.076 |
| 620 | LightGBM − Logistic_Regression | -0.0001 | [-0.0022, +0.0022] | 0.984 |
| 648 | LightGBM − Logistic_Regression | +0.0010 | [-0.0015, +0.0033] | 0.432 |
| 676 | LightGBM − Logistic_Regression | +0.0014 | [-0.0011, +0.0042] | 0.308 |
| 508 | LightGBM − Persistence_7d | +0.1475 | [+0.1313, +0.1646] | 0.000 |
| 536 | LightGBM − Persistence_7d | +0.1539 | [+0.1369, +0.1693] | 0.000 |
| 564 | LightGBM − Persistence_7d | +0.1486 | [+0.1325, +0.1669] | 0.000 |
| 592 | LightGBM − Persistence_7d | +0.1389 | [+0.1229, +0.1568] | 0.000 |
| 620 | LightGBM − Persistence_7d | +0.1316 | [+0.1150, +0.1462] | 0.000 |
| 648 | LightGBM − Persistence_7d | +0.1475 | [+0.1331, +0.1644] | 0.000 |
| 676 | LightGBM − Persistence_7d | +0.1475 | [+0.1320, +0.1643] | 0.000 |
