# Rolling-Origin Backtest Report

Expanding-window backtest over 7 test cutoffs. Each fold retrains every model using only
cutoffs on the 14-day grid whose label windows end no later than the next set's first cutoff
(train: 200, 214, …, T−28; early-stopping val: T−14; test: T). Models use the 75 selected features.
`Frequency_Rate_60d` is a naive reference rule: the training-set purchase rate for households with the same
`baskets_count_60d`.

## ROC-AUC per fold

| Test cutoff | Train rows | Base rate | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 508 | 52,500 | 67.8% | 0.6972 | 0.8639 | 0.8800 | 0.8810 |
| 536 | 57,500 | 67.8% | 0.6887 | 0.8608 | 0.8784 | 0.8798 |
| 564 | 62,500 | 69.0% | 0.6971 | 0.8670 | 0.8843 | 0.8836 |
| 592 | 67,500 | 70.1% | 0.6905 | 0.8396 | 0.8543 | 0.8557 |
| 620 | 72,500 | 69.5% | 0.7008 | 0.8580 | 0.8733 | 0.8724 |
| 648 | 77,500 | 69.8% | 0.6992 | 0.8505 | 0.8585 | 0.8600 |
| 676 | 82,500 | 68.9% | 0.6984 | 0.8517 | 0.8701 | 0.8727 |
| **Mean ± std** | | | **0.6960 ± 0.0046** | **0.8559 ± 0.0094** | **0.8713 ± 0.0112** | **0.8722 ± 0.0107** |

## Brier Skill Score per fold

| Test cutoff | Heuristic_Rule | Frequency_Rate_60d | Logistic_Regression | LightGBM |
| :---: | :---: | :---: | :---: | :---: |
| 508 | -0.158 | 0.370 | 0.406 | 0.404 |
| 536 | -0.189 | 0.360 | 0.392 | 0.397 |
| 564 | -0.223 | 0.375 | 0.413 | 0.409 |
| 592 | -0.240 | 0.308 | 0.334 | 0.338 |
| 620 | -0.223 | 0.350 | 0.380 | 0.379 |
| 648 | -0.279 | 0.332 | 0.344 | 0.348 |
| 676 | -0.227 | 0.344 | 0.377 | 0.381 |
| **Mean ± std** | **-0.220 ± 0.038** | **0.348 ± 0.023** | **0.378 ± 0.030** | **0.379 ± 0.028** |

## LightGBM vs alternatives (ROC-AUC, paired bootstrap within each fold)

| Comparison | Folds where LightGBM is better | Mean difference | Folds with 95% CI excluding 0 |
| :--- | :---: | :---: | :---: |
| LightGBM − Frequency_Rate_60d | 7 / 7 | +0.0163 | 7 / 7 |
| LightGBM − Logistic_Regression | 5 / 7 | +0.0009 | 0 / 7 |

### Per-fold paired differences

| Test cutoff | Comparison | Δ ROC-AUC | 95% CI | p-value |
| :---: | :--- | :---: | :---: | :---: |
| 508 | LightGBM − Frequency_Rate_60d | +0.0171 | [+0.0107, +0.0237] | 0.000 |
| 536 | LightGBM − Frequency_Rate_60d | +0.0190 | [+0.0116, +0.0259] | 0.000 |
| 564 | LightGBM − Frequency_Rate_60d | +0.0166 | [+0.0105, +0.0223] | 0.000 |
| 592 | LightGBM − Frequency_Rate_60d | +0.0161 | [+0.0089, +0.0223] | 0.000 |
| 620 | LightGBM − Frequency_Rate_60d | +0.0144 | [+0.0084, +0.0211] | 0.000 |
| 648 | LightGBM − Frequency_Rate_60d | +0.0096 | [+0.0039, +0.0159] | 0.004 |
| 676 | LightGBM − Frequency_Rate_60d | +0.0210 | [+0.0143, +0.0280] | 0.000 |
| 508 | LightGBM − Logistic_Regression | +0.0010 | [-0.0013, +0.0034] | 0.388 |
| 536 | LightGBM − Logistic_Regression | +0.0014 | [-0.0010, +0.0035] | 0.276 |
| 564 | LightGBM − Logistic_Regression | -0.0007 | [-0.0029, +0.0013] | 0.496 |
| 592 | LightGBM − Logistic_Regression | +0.0014 | [-0.0008, +0.0038] | 0.244 |
| 620 | LightGBM − Logistic_Regression | -0.0008 | [-0.0033, +0.0017] | 0.492 |
| 648 | LightGBM − Logistic_Regression | +0.0015 | [-0.0005, +0.0039] | 0.188 |
| 676 | LightGBM − Logistic_Regression | +0.0026 | [-0.0001, +0.0052] | 0.064 |
