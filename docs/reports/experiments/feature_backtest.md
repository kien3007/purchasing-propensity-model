# Temporal research features: 7-fold confirmation

Mean ROC-AUC:

| model | config | roc_auc |
| --- | --- | --- |
| LightGBM | +survival | 0.8669 |
| LightGBM | +survival+hit_rate | 0.8671 |
| LightGBM | core | 0.8669 |
| Logistic | +survival | 0.8651 |
| Logistic | +survival+hit_rate | 0.8657 |
| Logistic | core | 0.8631 |

Delta vs core (paired bootstrap per fold):

| model | config | mean_delta | folds_better | folds_ci_excl_0 |
| --- | --- | --- | --- | --- |
| LightGBM | +survival | -0.0001 | 3 | 0 |
| LightGBM | +survival+hit_rate | 0.0001 | 5 | 0 |
| Logistic | +survival | 0.0020 | 7 | 2 |
| Logistic | +survival+hit_rate | 0.0026 | 7 | 3 |

| test_cutoff | model | config | roc_auc | delta_vs_core | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- |
| 500 | LightGBM | core | 0.8629 | nan | nan | nan |
| 500 | Logistic | core | 0.8618 | nan | nan | nan |
| 500 | LightGBM | +survival | 0.8617 | -0.0012 | -0.0029 | 0.0005 |
| 500 | Logistic | +survival | 0.8627 | 0.0009 | -0.0017 | 0.0037 |
| 500 | LightGBM | +survival+hit_rate | 0.8621 | -0.0008 | -0.0026 | 0.0010 |
| 500 | Logistic | +survival+hit_rate | 0.8627 | 0.0009 | -0.0021 | 0.0038 |
| 530 | LightGBM | core | 0.8680 | nan | nan | nan |
| 530 | Logistic | core | 0.8645 | nan | nan | nan |
| 530 | LightGBM | +survival | 0.8678 | -0.0002 | -0.0019 | 0.0015 |
| 530 | Logistic | +survival | 0.8669 | 0.0023 | -0.0004 | 0.0049 |
| 530 | LightGBM | +survival+hit_rate | 0.8682 | 0.0002 | -0.0016 | 0.0022 |
| 530 | Logistic | +survival+hit_rate | 0.8672 | 0.0026 | -0.0005 | 0.0056 |
| 560 | LightGBM | core | 0.8812 | nan | nan | nan |
| 560 | Logistic | core | 0.8786 | nan | nan | nan |
| 560 | LightGBM | +survival | 0.8816 | 0.0004 | -0.0011 | 0.0018 |
| 560 | Logistic | +survival | 0.8797 | 0.0010 | -0.0012 | 0.0030 |
| 560 | LightGBM | +survival+hit_rate | 0.8813 | 0.0001 | -0.0015 | 0.0016 |
| 560 | Logistic | +survival+hit_rate | 0.8791 | 0.0005 | -0.0019 | 0.0025 |
| 590 | LightGBM | core | 0.8643 | nan | nan | nan |
| 590 | Logistic | core | 0.8603 | nan | nan | nan |
| 590 | LightGBM | +survival | 0.8631 | -0.0012 | -0.0032 | 0.0004 |
| 590 | Logistic | +survival | 0.8608 | 0.0005 | -0.0025 | 0.0032 |
| 590 | LightGBM | +survival+hit_rate | 0.8629 | -0.0014 | -0.0035 | 0.0003 |
| 590 | Logistic | +survival+hit_rate | 0.8621 | 0.0018 | -0.0009 | 0.0046 |
| 620 | LightGBM | core | 0.8701 | nan | nan | nan |
| 620 | Logistic | core | 0.8666 | nan | nan | nan |
| 620 | LightGBM | +survival | 0.8701 | -0.0000 | -0.0014 | 0.0016 |
| 620 | Logistic | +survival | 0.8678 | 0.0012 | -0.0014 | 0.0035 |
| 620 | LightGBM | +survival+hit_rate | 0.8705 | 0.0005 | -0.0012 | 0.0021 |
| 620 | Logistic | +survival+hit_rate | 0.8694 | 0.0028 | 0.0002 | 0.0053 |
| 650 | LightGBM | core | 0.8537 | nan | nan | nan |
| 650 | Logistic | core | 0.8477 | nan | nan | nan |
| 650 | LightGBM | +survival | 0.8547 | 0.0009 | -0.0008 | 0.0028 |
| 650 | Logistic | +survival | 0.8507 | 0.0030 | 0.0006 | 0.0057 |
| 650 | LightGBM | +survival+hit_rate | 0.8547 | 0.0010 | -0.0008 | 0.0029 |
| 650 | Logistic | +survival+hit_rate | 0.8505 | 0.0029 | 0.0003 | 0.0054 |
| 680 | LightGBM | core | 0.8682 | nan | nan | nan |
| 680 | Logistic | core | 0.8621 | nan | nan | nan |
| 680 | LightGBM | +survival | 0.8690 | 0.0007 | -0.0013 | 0.0026 |
| 680 | Logistic | +survival | 0.8674 | 0.0054 | 0.0022 | 0.0078 |
| 680 | LightGBM | +survival+hit_rate | 0.8696 | 0.0014 | -0.0006 | 0.0033 |
| 680 | Logistic | +survival+hit_rate | 0.8689 | 0.0069 | 0.0038 | 0.0098 |
