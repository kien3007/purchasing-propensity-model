# Rolling-Origin Backtest Report

Expanding-window backtest over 7 test cutoffs. Each fold retrains every model using only
cutoffs on the 7-day grid whose label windows end no later than the next set's first cutoff
(train: 200, 207, …, T−14; early-stopping val: T−7; test: T). Models use the 155 selected features.
Baselines, simplest first: `Base_Rate` (training purchase rate for everyone, no skill), `Persistence_7d`
(training purchase rate of households that did / did not shop in the last 7 days), `Heuristic_Rule`
(on-rhythm rule on urgency_ratio), `Frequency_Rate_60d` (training purchase rate for households with the same
`baskets_count_60d`), Logistic Regression on the selected features.

## ROC-AUC per fold

| Test cutoff | Train rows | Base rate | Base_Rate | Persistence_7d | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 508 | 107,500 | 52.6% | 0.5000 | 0.7045 | 0.6606 | 0.8372 | 0.8506 | 0.8516 |
| 536 | 117,500 | 51.6% | 0.5000 | 0.6959 | 0.6601 | 0.8310 | 0.8460 | 0.8487 |
| 564 | 127,500 | 55.3% | 0.5000 | 0.6990 | 0.6512 | 0.8320 | 0.8466 | 0.8483 |
| 592 | 137,500 | 54.4% | 0.5000 | 0.6887 | 0.6575 | 0.8106 | 0.8250 | 0.8275 |
| 620 | 147,500 | 54.0% | 0.5000 | 0.7068 | 0.6652 | 0.8285 | 0.8372 | 0.8383 |
| 648 | 157,500 | 54.8% | 0.5000 | 0.6881 | 0.6693 | 0.8233 | 0.8354 | 0.8345 |
| 676 | 167,500 | 54.3% | 0.5000 | 0.6928 | 0.6583 | 0.8215 | 0.8392 | 0.8403 |
| **Mean ± std** | | | **0.5000 ± 0.0000** | **0.6965 ± 0.0073** | **0.6603 ± 0.0058** | **0.8263 ± 0.0087** | **0.8400 ± 0.0086** | **0.8413 ± 0.0087** |

## Brier Skill Score per fold

| Test cutoff | Base_Rate | Persistence_7d | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 508 | -0.000 | 0.167 | -0.051 | 0.340 | 0.365 | 0.369 |
| 536 | -0.001 | 0.153 | -0.058 | 0.327 | 0.353 | 0.362 |
| 564 | -0.002 | 0.156 | -0.100 | 0.327 | 0.356 | 0.359 |
| 592 | -0.001 | 0.143 | -0.066 | 0.287 | 0.313 | 0.317 |
| 620 | -0.000 | 0.170 | -0.057 | 0.323 | 0.339 | 0.341 |
| 648 | -0.001 | 0.136 | -0.079 | 0.312 | 0.334 | 0.310 |
| 676 | -0.001 | 0.147 | -0.080 | 0.310 | 0.344 | 0.346 |
| **Mean ± std** | **-0.001 ± 0.001** | **0.153 ± 0.012** | **-0.070 ± 0.017** | **0.318 ± 0.017** | **0.344 ± 0.017** | **0.344 ± 0.022** |

## LightGBM vs alternatives (ROC-AUC, paired bootstrap within each fold)

| Comparison | Folds where LightGBM is better | Mean difference | Folds with 95% CI excluding 0 |
| :--- | :---: | :---: | :---: |
| LightGBM − Frequency_Rate_60d | 7 / 7 | +0.0150 | 7 / 7 |
| LightGBM − Heuristic_Rule | 7 / 7 | +0.1810 | 7 / 7 |
| LightGBM − Logistic_Regression | 6 / 7 | +0.0013 | 0 / 7 |
| LightGBM − Persistence_7d | 7 / 7 | +0.1448 | 7 / 7 |

### Per-fold paired differences

| Test cutoff | Comparison | Δ ROC-AUC | 95% CI | p-value |
| :---: | :--- | :---: | :---: | :---: |
| 508 | LightGBM − Frequency_Rate_60d | +0.0144 | [+0.0088, +0.0201] | 0.000 |
| 536 | LightGBM − Frequency_Rate_60d | +0.0178 | [+0.0113, +0.0238] | 0.000 |
| 564 | LightGBM − Frequency_Rate_60d | +0.0163 | [+0.0104, +0.0214] | 0.000 |
| 592 | LightGBM − Frequency_Rate_60d | +0.0169 | [+0.0101, +0.0235] | 0.000 |
| 620 | LightGBM − Frequency_Rate_60d | +0.0098 | [+0.0038, +0.0156] | 0.000 |
| 648 | LightGBM − Frequency_Rate_60d | +0.0113 | [+0.0066, +0.0159] | 0.000 |
| 676 | LightGBM − Frequency_Rate_60d | +0.0188 | [+0.0124, +0.0253] | 0.000 |
| 508 | LightGBM − Heuristic_Rule | +0.1909 | [+0.1704, +0.2107] | 0.000 |
| 536 | LightGBM − Heuristic_Rule | +0.1886 | [+0.1644, +0.2103] | 0.000 |
| 564 | LightGBM − Heuristic_Rule | +0.1971 | [+0.1772, +0.2195] | 0.000 |
| 592 | LightGBM − Heuristic_Rule | +0.1700 | [+0.1498, +0.1913] | 0.000 |
| 620 | LightGBM − Heuristic_Rule | +0.1731 | [+0.1518, +0.1945] | 0.000 |
| 648 | LightGBM − Heuristic_Rule | +0.1652 | [+0.1460, +0.1844] | 0.000 |
| 676 | LightGBM − Heuristic_Rule | +0.1821 | [+0.1615, +0.2049] | 0.000 |
| 508 | LightGBM − Logistic_Regression | +0.0009 | [-0.0014, +0.0033] | 0.416 |
| 536 | LightGBM − Logistic_Regression | +0.0028 | [-0.0001, +0.0052] | 0.056 |
| 564 | LightGBM − Logistic_Regression | +0.0017 | [-0.0007, +0.0042] | 0.168 |
| 592 | LightGBM − Logistic_Regression | +0.0026 | [-0.0002, +0.0054] | 0.068 |
| 620 | LightGBM − Logistic_Regression | +0.0011 | [-0.0015, +0.0036] | 0.392 |
| 648 | LightGBM − Logistic_Regression | -0.0009 | [-0.0039, +0.0018] | 0.596 |
| 676 | LightGBM − Logistic_Regression | +0.0011 | [-0.0015, +0.0039] | 0.420 |
| 508 | LightGBM − Persistence_7d | +0.1470 | [+0.1309, +0.1641] | 0.000 |
| 536 | LightGBM − Persistence_7d | +0.1529 | [+0.1361, +0.1684] | 0.000 |
| 564 | LightGBM − Persistence_7d | +0.1493 | [+0.1334, +0.1678] | 0.000 |
| 592 | LightGBM − Persistence_7d | +0.1388 | [+0.1231, +0.1565] | 0.000 |
| 620 | LightGBM − Persistence_7d | +0.1315 | [+0.1152, +0.1462] | 0.000 |
| 648 | LightGBM − Persistence_7d | +0.1465 | [+0.1325, +0.1629] | 0.000 |
| 676 | LightGBM − Persistence_7d | +0.1476 | [+0.1321, +0.1648] | 0.000 |
