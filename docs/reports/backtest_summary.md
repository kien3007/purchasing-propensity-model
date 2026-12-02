# Rolling-Origin Backtest Report

Expanding-window backtest over 7 test cutoffs. Each fold retrains every model using only
cutoffs on the 7-day grid whose label windows end no later than the next set's first cutoff
(train: 200, 207, …, T−14; early-stopping val: T−7; test: T). Models use the 75 model features.
Baselines, simplest first: `Base_Rate` (training purchase rate for everyone, no skill), `Persistence_7d`
(training purchase rate of households that did / did not shop in the last 7 days), `Heuristic_Rule`
(on-rhythm rule on urgency_ratio), `Frequency_Rate_60d` (training purchase rate for households with the same
`baskets_count_60d`), Logistic Regression on the selected features.

## ROC-AUC per fold

| Test cutoff | Train rows | Base rate | Base_Rate | Persistence_7d | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 508 | 107,500 | 52.6% | 0.5000 | 0.7045 | 0.6606 | 0.8372 | 0.8511 | 0.8514 |
| 536 | 117,500 | 51.6% | 0.5000 | 0.6959 | 0.6601 | 0.8310 | 0.8445 | 0.8497 |
| 564 | 127,500 | 55.3% | 0.5000 | 0.6990 | 0.6512 | 0.8320 | 0.8474 | 0.8507 |
| 592 | 137,500 | 54.4% | 0.5000 | 0.6887 | 0.6575 | 0.8106 | 0.8261 | 0.8282 |
| 620 | 147,500 | 54.0% | 0.5000 | 0.7068 | 0.6652 | 0.8285 | 0.8378 | 0.8388 |
| 648 | 157,500 | 54.8% | 0.5000 | 0.6881 | 0.6693 | 0.8233 | 0.8341 | 0.8383 |
| 676 | 167,500 | 54.3% | 0.5000 | 0.6928 | 0.6583 | 0.8215 | 0.8389 | 0.8407 |
| **Mean ± std** | | | **0.5000 ± 0.0000** | **0.6965 ± 0.0073** | **0.6603 ± 0.0058** | **0.8263 ± 0.0087** | **0.8400 ± 0.0085** | **0.8425 ± 0.0085** |

## Brier Skill Score per fold

| Test cutoff | Base_Rate | Persistence_7d | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 508 | -0.000 | 0.167 | -0.051 | 0.340 | 0.367 | 0.368 |
| 536 | -0.001 | 0.153 | -0.058 | 0.327 | 0.352 | 0.364 |
| 564 | -0.002 | 0.156 | -0.100 | 0.327 | 0.357 | 0.364 |
| 592 | -0.001 | 0.143 | -0.066 | 0.287 | 0.315 | 0.319 |
| 620 | -0.000 | 0.170 | -0.057 | 0.323 | 0.340 | 0.342 |
| 648 | -0.001 | 0.136 | -0.079 | 0.312 | 0.331 | 0.339 |
| 676 | -0.001 | 0.147 | -0.080 | 0.310 | 0.344 | 0.347 |
| **Mean ± std** | **-0.001 ± 0.001** | **0.153 ± 0.012** | **-0.070 ± 0.017** | **0.318 ± 0.017** | **0.344 ± 0.017** | **0.349 ± 0.018** |

## LightGBM vs alternatives (ROC-AUC, paired bootstrap within each fold)

| Comparison | Folds where LightGBM is better | Mean difference | Folds with 95% CI excluding 0 |
| :--- | :---: | :---: | :---: |
| LightGBM − Frequency_Rate_60d | 7 / 7 | +0.0163 | 7 / 7 |
| LightGBM − Heuristic_Rule | 7 / 7 | +0.1822 | 7 / 7 |
| LightGBM − Logistic_Regression | 7 / 7 | +0.0026 | 3 / 7 |
| LightGBM − Persistence_7d | 7 / 7 | +0.1460 | 7 / 7 |

### Per-fold paired differences

| Test cutoff | Comparison | Δ ROC-AUC | 95% CI | p-value |
| :---: | :--- | :---: | :---: | :---: |
| 508 | LightGBM − Frequency_Rate_60d | +0.0142 | [+0.0085, +0.0197] | 0.000 |
| 536 | LightGBM − Frequency_Rate_60d | +0.0187 | [+0.0121, +0.0251] | 0.000 |
| 564 | LightGBM − Frequency_Rate_60d | +0.0187 | [+0.0128, +0.0241] | 0.000 |
| 592 | LightGBM − Frequency_Rate_60d | +0.0176 | [+0.0106, +0.0243] | 0.000 |
| 620 | LightGBM − Frequency_Rate_60d | +0.0103 | [+0.0043, +0.0155] | 0.000 |
| 648 | LightGBM − Frequency_Rate_60d | +0.0151 | [+0.0096, +0.0211] | 0.000 |
| 676 | LightGBM − Frequency_Rate_60d | +0.0192 | [+0.0126, +0.0257] | 0.000 |
| 508 | LightGBM − Heuristic_Rule | +0.1907 | [+0.1697, +0.2104] | 0.000 |
| 536 | LightGBM − Heuristic_Rule | +0.1895 | [+0.1658, +0.2115] | 0.000 |
| 564 | LightGBM − Heuristic_Rule | +0.1995 | [+0.1793, +0.2222] | 0.000 |
| 592 | LightGBM − Heuristic_Rule | +0.1707 | [+0.1503, +0.1925] | 0.000 |
| 620 | LightGBM − Heuristic_Rule | +0.1736 | [+0.1529, +0.1953] | 0.000 |
| 648 | LightGBM − Heuristic_Rule | +0.1690 | [+0.1497, +0.1890] | 0.000 |
| 676 | LightGBM − Heuristic_Rule | +0.1825 | [+0.1616, +0.2054] | 0.000 |
| 508 | LightGBM − Logistic_Regression | +0.0003 | [-0.0020, +0.0027] | 0.760 |
| 536 | LightGBM − Logistic_Regression | +0.0052 | [+0.0022, +0.0083] | 0.000 |
| 564 | LightGBM − Logistic_Regression | +0.0033 | [+0.0010, +0.0062] | 0.008 |
| 592 | LightGBM − Logistic_Regression | +0.0021 | [-0.0008, +0.0049] | 0.140 |
| 620 | LightGBM − Logistic_Regression | +0.0011 | [-0.0015, +0.0038] | 0.384 |
| 648 | LightGBM − Logistic_Regression | +0.0043 | [+0.0018, +0.0068] | 0.000 |
| 676 | LightGBM − Logistic_Regression | +0.0019 | [-0.0006, +0.0049] | 0.168 |
| 508 | LightGBM − Persistence_7d | +0.1469 | [+0.1302, +0.1636] | 0.000 |
| 536 | LightGBM − Persistence_7d | +0.1538 | [+0.1367, +0.1690] | 0.000 |
| 564 | LightGBM − Persistence_7d | +0.1517 | [+0.1355, +0.1699] | 0.000 |
| 592 | LightGBM − Persistence_7d | +0.1395 | [+0.1236, +0.1574] | 0.000 |
| 620 | LightGBM − Persistence_7d | +0.1320 | [+0.1154, +0.1466] | 0.000 |
| 648 | LightGBM − Persistence_7d | +0.1503 | [+0.1359, +0.1668] | 0.000 |
| 676 | LightGBM − Persistence_7d | +0.1480 | [+0.1326, +0.1654] | 0.000 |
