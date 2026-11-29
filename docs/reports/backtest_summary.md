# Rolling-Origin Backtest Report

Expanding-window backtest over 7 test cutoffs. Each fold retrains every model using only
cutoffs on the 7-day grid whose label windows end no later than the next set's first cutoff
(train: 200, 207, …, T−14; early-stopping val: T−7; test: T). Models use the 186 selected features.
Baselines, simplest first: `Base_Rate` (training purchase rate for everyone, no skill), `Persistence_7d`
(training purchase rate of households that did / did not shop in the last 7 days), `Heuristic_Rule`
(on-rhythm rule on urgency_ratio), `Frequency_Rate_60d` (training purchase rate for households with the same
`baskets_count_60d`), Logistic Regression on the selected features.

## ROC-AUC per fold

| Test cutoff | Train rows | Base rate | Base_Rate | Persistence_7d | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 508 | 107,500 | 52.6% | 0.5000 | 0.7045 | 0.6606 | 0.8372 | 0.8513 | 0.8526 |
| 536 | 117,500 | 51.6% | 0.5000 | 0.6959 | 0.6601 | 0.8310 | 0.8469 | 0.8493 |
| 564 | 127,500 | 55.3% | 0.5000 | 0.6990 | 0.6512 | 0.8320 | 0.8469 | 0.8484 |
| 592 | 137,500 | 54.4% | 0.5000 | 0.6887 | 0.6575 | 0.8106 | 0.8259 | 0.8279 |
| 620 | 147,500 | 54.0% | 0.5000 | 0.7068 | 0.6652 | 0.8285 | 0.8367 | 0.8383 |
| 648 | 157,500 | 54.8% | 0.5000 | 0.6881 | 0.6693 | 0.8233 | 0.8357 | 0.8333 |
| 676 | 167,500 | 54.3% | 0.5000 | 0.6928 | 0.6583 | 0.8215 | 0.8410 | 0.8408 |
| **Mean ± std** | | | **0.5000 ± 0.0000** | **0.6965 ± 0.0073** | **0.6603 ± 0.0058** | **0.8263 ± 0.0087** | **0.8406 ± 0.0087** | **0.8415 ± 0.0091** |

## Brier Skill Score per fold

| Test cutoff | Base_Rate | Persistence_7d | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 508 | -0.000 | 0.167 | -0.051 | 0.340 | 0.367 | 0.371 |
| 536 | -0.001 | 0.153 | -0.058 | 0.327 | 0.356 | 0.363 |
| 564 | -0.002 | 0.156 | -0.100 | 0.327 | 0.357 | 0.359 |
| 592 | -0.001 | 0.143 | -0.066 | 0.287 | 0.315 | 0.318 |
| 620 | -0.000 | 0.170 | -0.057 | 0.323 | 0.338 | 0.341 |
| 648 | -0.001 | 0.136 | -0.079 | 0.312 | 0.336 | 0.278 |
| 676 | -0.001 | 0.147 | -0.080 | 0.310 | 0.347 | 0.347 |
| **Mean ± std** | **-0.001 ± 0.001** | **0.153 ± 0.012** | **-0.070 ± 0.017** | **0.318 ± 0.017** | **0.345 ± 0.017** | **0.340 ± 0.032** |

## LightGBM vs alternatives (ROC-AUC, paired bootstrap within each fold)

| Comparison | Folds where LightGBM is better | Mean difference | Folds with 95% CI excluding 0 |
| :--- | :---: | :---: | :---: |
| LightGBM − Frequency_Rate_60d | 7 / 7 | +0.0152 | 7 / 7 |
| LightGBM − Heuristic_Rule | 7 / 7 | +0.1812 | 7 / 7 |
| LightGBM − Logistic_Regression | 5 / 7 | +0.0009 | 0 / 7 |
| LightGBM − Persistence_7d | 7 / 7 | +0.1450 | 7 / 7 |

### Per-fold paired differences

| Test cutoff | Comparison | Δ ROC-AUC | 95% CI | p-value |
| :---: | :--- | :---: | :---: | :---: |
| 508 | LightGBM − Frequency_Rate_60d | +0.0154 | [+0.0096, +0.0211] | 0.000 |
| 536 | LightGBM − Frequency_Rate_60d | +0.0184 | [+0.0119, +0.0244] | 0.000 |
| 564 | LightGBM − Frequency_Rate_60d | +0.0164 | [+0.0107, +0.0214] | 0.000 |
| 592 | LightGBM − Frequency_Rate_60d | +0.0173 | [+0.0103, +0.0239] | 0.000 |
| 620 | LightGBM − Frequency_Rate_60d | +0.0098 | [+0.0039, +0.0151] | 0.000 |
| 648 | LightGBM − Frequency_Rate_60d | +0.0100 | [+0.0055, +0.0149] | 0.000 |
| 676 | LightGBM − Frequency_Rate_60d | +0.0194 | [+0.0129, +0.0259] | 0.000 |
| 508 | LightGBM − Heuristic_Rule | +0.1919 | [+0.1716, +0.2118] | 0.000 |
| 536 | LightGBM − Heuristic_Rule | +0.1892 | [+0.1651, +0.2108] | 0.000 |
| 564 | LightGBM − Heuristic_Rule | +0.1972 | [+0.1776, +0.2194] | 0.000 |
| 592 | LightGBM − Heuristic_Rule | +0.1703 | [+0.1500, +0.1920] | 0.000 |
| 620 | LightGBM − Heuristic_Rule | +0.1730 | [+0.1521, +0.1944] | 0.000 |
| 648 | LightGBM − Heuristic_Rule | +0.1640 | [+0.1452, +0.1833] | 0.000 |
| 676 | LightGBM − Heuristic_Rule | +0.1826 | [+0.1619, +0.2056] | 0.000 |
| 508 | LightGBM − Logistic_Regression | +0.0013 | [-0.0011, +0.0037] | 0.288 |
| 536 | LightGBM − Logistic_Regression | +0.0024 | [-0.0002, +0.0048] | 0.060 |
| 564 | LightGBM − Logistic_Regression | +0.0014 | [-0.0008, +0.0037] | 0.236 |
| 592 | LightGBM − Logistic_Regression | +0.0020 | [-0.0009, +0.0048] | 0.152 |
| 620 | LightGBM − Logistic_Regression | +0.0015 | [-0.0008, +0.0038] | 0.176 |
| 648 | LightGBM − Logistic_Regression | -0.0024 | [-0.0056, +0.0007] | 0.160 |
| 676 | LightGBM − Logistic_Regression | -0.0001 | [-0.0025, +0.0025] | 0.912 |
| 508 | LightGBM − Persistence_7d | +0.1481 | [+0.1319, +0.1652] | 0.000 |
| 536 | LightGBM − Persistence_7d | +0.1535 | [+0.1362, +0.1689] | 0.000 |
| 564 | LightGBM − Persistence_7d | +0.1494 | [+0.1334, +0.1678] | 0.000 |
| 592 | LightGBM − Persistence_7d | +0.1392 | [+0.1234, +0.1571] | 0.000 |
| 620 | LightGBM − Persistence_7d | +0.1315 | [+0.1149, +0.1461] | 0.000 |
| 648 | LightGBM − Persistence_7d | +0.1452 | [+0.1313, +0.1614] | 0.000 |
| 676 | LightGBM − Persistence_7d | +0.1481 | [+0.1325, +0.1653] | 0.000 |
