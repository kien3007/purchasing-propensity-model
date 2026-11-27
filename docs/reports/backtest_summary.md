# Rolling-Origin Backtest Report

Expanding-window backtest over 7 test cutoffs. Each fold retrains every model using only
cutoffs on the 7-day grid whose label windows end no later than the next set's first cutoff
(train: 200, 207, …, T−14; early-stopping val: T−7; test: T). Models use the 45 selected features.
Baselines, simplest first: `Base_Rate` (training purchase rate for everyone, no skill), `Persistence_7d`
(training purchase rate of households that did / did not shop in the last 7 days), `Heuristic_Rule`
(on-rhythm rule on urgency_ratio), `Frequency_Rate_60d` (training purchase rate for households with the same
`baskets_count_60d`), Logistic Regression on the selected features.

## ROC-AUC per fold

| Test cutoff | Train rows | Base rate | Base_Rate | Persistence_7d | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 508 | 107,500 | 52.6% | 0.5000 | 0.7045 | 0.6606 | 0.8372 | 0.8510 | 0.8521 |
| 536 | 117,500 | 51.6% | 0.5000 | 0.6959 | 0.6601 | 0.8310 | 0.8448 | 0.8488 |
| 564 | 127,500 | 55.3% | 0.5000 | 0.6990 | 0.6512 | 0.8320 | 0.8469 | 0.8476 |
| 592 | 137,500 | 54.4% | 0.5000 | 0.6887 | 0.6575 | 0.8106 | 0.8246 | 0.8270 |
| 620 | 147,500 | 54.0% | 0.5000 | 0.7068 | 0.6652 | 0.8285 | 0.8382 | 0.8370 |
| 648 | 157,500 | 54.8% | 0.5000 | 0.6881 | 0.6693 | 0.8233 | 0.8347 | 0.8354 |
| 676 | 167,500 | 54.3% | 0.5000 | 0.6928 | 0.6583 | 0.8215 | 0.8378 | 0.8403 |
| **Mean ± std** | | | **0.5000 ± 0.0000** | **0.6965 ± 0.0073** | **0.6603 ± 0.0058** | **0.8263 ± 0.0087** | **0.8397 ± 0.0088** | **0.8412 ± 0.0089** |

## Brier Skill Score per fold

| Test cutoff | Base_Rate | Persistence_7d | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 508 | -0.000 | 0.167 | -0.051 | 0.340 | 0.368 | 0.370 |
| 536 | -0.001 | 0.153 | -0.058 | 0.327 | 0.352 | 0.363 |
| 564 | -0.002 | 0.156 | -0.100 | 0.327 | 0.357 | 0.357 |
| 592 | -0.001 | 0.143 | -0.066 | 0.287 | 0.312 | 0.316 |
| 620 | -0.000 | 0.170 | -0.057 | 0.323 | 0.341 | 0.339 |
| 648 | -0.001 | 0.136 | -0.079 | 0.312 | 0.333 | 0.333 |
| 676 | -0.001 | 0.147 | -0.080 | 0.310 | 0.341 | 0.346 |
| **Mean ± std** | **-0.001 ± 0.001** | **0.153 ± 0.012** | **-0.070 ± 0.017** | **0.318 ± 0.017** | **0.343 ± 0.018** | **0.346 ± 0.019** |

## LightGBM vs alternatives (ROC-AUC, paired bootstrap within each fold)

| Comparison | Folds where LightGBM is better | Mean difference | Folds with 95% CI excluding 0 |
| :--- | :---: | :---: | :---: |
| LightGBM − Frequency_Rate_60d | 7 / 7 | +0.0149 | 7 / 7 |
| LightGBM − Heuristic_Rule | 7 / 7 | +0.1809 | 7 / 7 |
| LightGBM − Logistic_Regression | 6 / 7 | +0.0015 | 2 / 7 |
| LightGBM − Persistence_7d | 7 / 7 | +0.1446 | 7 / 7 |

### Per-fold paired differences

| Test cutoff | Comparison | Δ ROC-AUC | 95% CI | p-value |
| :---: | :--- | :---: | :---: | :---: |
| 508 | LightGBM − Frequency_Rate_60d | +0.0149 | [+0.0091, +0.0209] | 0.000 |
| 536 | LightGBM − Frequency_Rate_60d | +0.0179 | [+0.0116, +0.0238] | 0.000 |
| 564 | LightGBM − Frequency_Rate_60d | +0.0156 | [+0.0100, +0.0206] | 0.000 |
| 592 | LightGBM − Frequency_Rate_60d | +0.0165 | [+0.0093, +0.0230] | 0.000 |
| 620 | LightGBM − Frequency_Rate_60d | +0.0085 | [+0.0023, +0.0139] | 0.008 |
| 648 | LightGBM − Frequency_Rate_60d | +0.0121 | [+0.0068, +0.0173] | 0.000 |
| 676 | LightGBM − Frequency_Rate_60d | +0.0188 | [+0.0121, +0.0255] | 0.000 |
| 508 | LightGBM − Heuristic_Rule | +0.1914 | [+0.1708, +0.2111] | 0.000 |
| 536 | LightGBM − Heuristic_Rule | +0.1887 | [+0.1647, +0.2105] | 0.000 |
| 564 | LightGBM − Heuristic_Rule | +0.1964 | [+0.1767, +0.2186] | 0.000 |
| 592 | LightGBM − Heuristic_Rule | +0.1695 | [+0.1495, +0.1912] | 0.000 |
| 620 | LightGBM − Heuristic_Rule | +0.1718 | [+0.1506, +0.1929] | 0.000 |
| 648 | LightGBM − Heuristic_Rule | +0.1661 | [+0.1471, +0.1854] | 0.000 |
| 676 | LightGBM − Heuristic_Rule | +0.1821 | [+0.1613, +0.2047] | 0.000 |
| 508 | LightGBM − Logistic_Regression | +0.0010 | [-0.0014, +0.0035] | 0.392 |
| 536 | LightGBM − Logistic_Regression | +0.0040 | [+0.0015, +0.0067] | 0.000 |
| 564 | LightGBM − Logistic_Regression | +0.0007 | [-0.0013, +0.0029] | 0.484 |
| 592 | LightGBM − Logistic_Regression | +0.0025 | [-0.0002, +0.0050] | 0.068 |
| 620 | LightGBM − Logistic_Regression | -0.0012 | [-0.0038, +0.0016] | 0.404 |
| 648 | LightGBM − Logistic_Regression | +0.0006 | [-0.0017, +0.0030] | 0.672 |
| 676 | LightGBM − Logistic_Regression | +0.0025 | [+0.0001, +0.0058] | 0.044 |
| 508 | LightGBM − Persistence_7d | +0.1476 | [+0.1314, +0.1646] | 0.000 |
| 536 | LightGBM − Persistence_7d | +0.1530 | [+0.1361, +0.1683] | 0.000 |
| 564 | LightGBM − Persistence_7d | +0.1486 | [+0.1327, +0.1669] | 0.000 |
| 592 | LightGBM − Persistence_7d | +0.1384 | [+0.1224, +0.1560] | 0.000 |
| 620 | LightGBM − Persistence_7d | +0.1302 | [+0.1141, +0.1449] | 0.000 |
| 648 | LightGBM − Persistence_7d | +0.1473 | [+0.1331, +0.1641] | 0.000 |
| 676 | LightGBM − Persistence_7d | +0.1476 | [+0.1318, +0.1643] | 0.000 |
