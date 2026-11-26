# Temporal research features: 7-fold confirmation

Mean ROC-AUC:

| model | config | roc_auc |
| --- | --- | --- |
| LightGBM | +survival | 0.8712 |
| LightGBM | +survival+hit_rate | 0.8717 |
| LightGBM | core | 0.8712 |
| Logistic | +survival | 0.8693 |
| Logistic | +survival+hit_rate | 0.8702 |
| Logistic | core | 0.8677 |

Delta vs core (paired bootstrap per fold):

| model | config | mean_delta | folds_better | folds_ci_excl_0 |
| --- | --- | --- | --- | --- |
| LightGBM | +survival | -0.0000 | 2 | 0 |
| LightGBM | +survival+hit_rate | 0.0005 | 5 | 1 |
| Logistic | +survival | 0.0016 | 6 | 3 |
| Logistic | +survival+hit_rate | 0.0025 | 7 | 3 |

| test_cutoff | model | config | roc_auc | delta_vs_core | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- |
| 508 | LightGBM | core | 0.8794 | nan | nan | nan |
| 508 | Logistic | core | 0.8766 | nan | nan | nan |
| 508 | LightGBM | +survival | 0.8802 | 0.0007 | -0.0007 | 0.0021 |
| 508 | Logistic | +survival | 0.8789 | 0.0023 | 0.0001 | 0.0046 |
| 508 | LightGBM | +survival+hit_rate | 0.8810 | 0.0016 | 0.0001 | 0.0031 |
| 508 | Logistic | +survival+hit_rate | 0.8794 | 0.0027 | 0.0002 | 0.0052 |
| 536 | LightGBM | core | 0.8795 | nan | nan | nan |
| 536 | Logistic | core | 0.8772 | nan | nan | nan |
| 536 | LightGBM | +survival | 0.8791 | -0.0004 | -0.0018 | 0.0010 |
| 536 | Logistic | +survival | 0.8776 | 0.0004 | -0.0019 | 0.0027 |
| 536 | LightGBM | +survival+hit_rate | 0.8792 | -0.0003 | -0.0019 | 0.0013 |
| 536 | Logistic | +survival+hit_rate | 0.8775 | 0.0003 | -0.0019 | 0.0029 |
| 564 | LightGBM | core | 0.8826 | nan | nan | nan |
| 564 | Logistic | core | 0.8816 | nan | nan | nan |
| 564 | LightGBM | +survival | 0.8825 | -0.0001 | -0.0017 | 0.0019 |
| 564 | Logistic | +survival | 0.8798 | -0.0018 | -0.0041 | 0.0007 |
| 564 | LightGBM | +survival+hit_rate | 0.8832 | 0.0007 | -0.0009 | 0.0024 |
| 564 | Logistic | +survival+hit_rate | 0.8820 | 0.0004 | -0.0018 | 0.0027 |
| 592 | LightGBM | core | 0.8549 | nan | nan | nan |
| 592 | Logistic | core | 0.8515 | nan | nan | nan |
| 592 | LightGBM | +survival | 0.8545 | -0.0004 | -0.0017 | 0.0009 |
| 592 | Logistic | +survival | 0.8531 | 0.0016 | -0.0009 | 0.0042 |
| 592 | LightGBM | +survival+hit_rate | 0.8550 | 0.0001 | -0.0015 | 0.0018 |
| 592 | Logistic | +survival+hit_rate | 0.8538 | 0.0023 | -0.0005 | 0.0048 |
| 620 | LightGBM | core | 0.8704 | nan | nan | nan |
| 620 | Logistic | core | 0.8678 | nan | nan | nan |
| 620 | LightGBM | +survival | 0.8716 | 0.0012 | -0.0005 | 0.0029 |
| 620 | Logistic | +survival | 0.8701 | 0.0023 | 0.0001 | 0.0044 |
| 620 | LightGBM | +survival+hit_rate | 0.8721 | 0.0017 | -0.0000 | 0.0036 |
| 620 | Logistic | +survival+hit_rate | 0.8720 | 0.0041 | 0.0017 | 0.0067 |
| 648 | LightGBM | core | 0.8606 | nan | nan | nan |
| 648 | Logistic | core | 0.8552 | nan | nan | nan |
| 648 | LightGBM | +survival | 0.8599 | -0.0007 | -0.0023 | 0.0011 |
| 648 | Logistic | +survival | 0.8568 | 0.0016 | -0.0008 | 0.0042 |
| 648 | LightGBM | +survival+hit_rate | 0.8608 | 0.0002 | -0.0016 | 0.0020 |
| 648 | Logistic | +survival+hit_rate | 0.8576 | 0.0024 | -0.0002 | 0.0048 |
| 676 | LightGBM | core | 0.8714 | nan | nan | nan |
| 676 | Logistic | core | 0.8640 | nan | nan | nan |
| 676 | LightGBM | +survival | 0.8708 | -0.0005 | -0.0027 | 0.0019 |
| 676 | Logistic | +survival | 0.8688 | 0.0047 | 0.0023 | 0.0074 |
| 676 | LightGBM | +survival+hit_rate | 0.8708 | -0.0005 | -0.0030 | 0.0021 |
| 676 | Logistic | +survival+hit_rate | 0.8693 | 0.0052 | 0.0026 | 0.0081 |
