# Temporal research features: 7-fold confirmation

Mean ROC-AUC:

| model | config | roc_auc |
| --- | --- | --- |
| LightGBM | +survival | 0.8397 |
| LightGBM | +survival+hit_rate | 0.8406 |
| LightGBM | core | 0.8392 |
| Logistic | +survival | 0.8373 |
| Logistic | +survival+hit_rate | 0.8390 |
| Logistic | core | 0.8351 |

Delta vs core (paired bootstrap per fold):

| model | config | mean_delta | folds_better | folds_ci_excl_0 |
| --- | --- | --- | --- | --- |
| LightGBM | +survival | 0.0005 | 4 | 1 |
| LightGBM | +survival+hit_rate | 0.0014 | 6 | 3 |
| Logistic | +survival | 0.0022 | 7 | 1 |
| Logistic | +survival+hit_rate | 0.0039 | 7 | 5 |

| test_cutoff | model | config | roc_auc | delta_vs_core | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- |
| 508 | LightGBM | core | 0.8504 | nan | nan | nan |
| 508 | Logistic | core | 0.8447 | nan | nan | nan |
| 508 | LightGBM | +survival | 0.8515 | 0.0011 | -0.0002 | 0.0024 |
| 508 | Logistic | +survival | 0.8502 | 0.0054 | 0.0025 | 0.0085 |
| 508 | LightGBM | +survival+hit_rate | 0.8520 | 0.0017 | 0.0001 | 0.0032 |
| 508 | Logistic | +survival+hit_rate | 0.8511 | 0.0063 | 0.0035 | 0.0093 |
| 536 | LightGBM | core | 0.8468 | nan | nan | nan |
| 536 | Logistic | core | 0.8426 | nan | nan | nan |
| 536 | LightGBM | +survival | 0.8461 | -0.0007 | -0.0021 | 0.0010 |
| 536 | Logistic | +survival | 0.8427 | 0.0001 | -0.0028 | 0.0030 |
| 536 | LightGBM | +survival+hit_rate | 0.8474 | 0.0007 | -0.0010 | 0.0025 |
| 536 | Logistic | +survival+hit_rate | 0.8441 | 0.0016 | -0.0012 | 0.0047 |
| 564 | LightGBM | core | 0.8465 | nan | nan | nan |
| 564 | Logistic | core | 0.8429 | nan | nan | nan |
| 564 | LightGBM | +survival | 0.8465 | 0.0001 | -0.0013 | 0.0015 |
| 564 | Logistic | +survival | 0.8435 | 0.0006 | -0.0024 | 0.0034 |
| 564 | LightGBM | +survival+hit_rate | 0.8478 | 0.0013 | -0.0003 | 0.0028 |
| 564 | Logistic | +survival+hit_rate | 0.8452 | 0.0023 | -0.0008 | 0.0051 |
| 592 | LightGBM | core | 0.8204 | nan | nan | nan |
| 592 | Logistic | core | 0.8206 | nan | nan | nan |
| 592 | LightGBM | +survival | 0.8255 | 0.0051 | 0.0019 | 0.0084 |
| 592 | Logistic | +survival | 0.8227 | 0.0021 | -0.0008 | 0.0052 |
| 592 | LightGBM | +survival+hit_rate | 0.8252 | 0.0048 | 0.0017 | 0.0083 |
| 592 | Logistic | +survival+hit_rate | 0.8243 | 0.0037 | 0.0009 | 0.0066 |
| 620 | LightGBM | core | 0.8366 | nan | nan | nan |
| 620 | Logistic | core | 0.8347 | nan | nan | nan |
| 620 | LightGBM | +survival | 0.8369 | 0.0003 | -0.0011 | 0.0017 |
| 620 | Logistic | +survival | 0.8362 | 0.0016 | -0.0009 | 0.0045 |
| 620 | LightGBM | +survival+hit_rate | 0.8385 | 0.0018 | 0.0002 | 0.0039 |
| 620 | Logistic | +survival+hit_rate | 0.8374 | 0.0027 | 0.0001 | 0.0058 |
| 648 | LightGBM | core | 0.8354 | nan | nan | nan |
| 648 | Logistic | core | 0.8294 | nan | nan | nan |
| 648 | LightGBM | +survival | 0.8347 | -0.0008 | -0.0029 | 0.0011 |
| 648 | Logistic | +survival | 0.8325 | 0.0031 | -0.0002 | 0.0062 |
| 648 | LightGBM | +survival+hit_rate | 0.8358 | 0.0004 | -0.0014 | 0.0023 |
| 648 | Logistic | +survival+hit_rate | 0.8343 | 0.0049 | 0.0020 | 0.0078 |
| 676 | LightGBM | core | 0.8384 | nan | nan | nan |
| 676 | Logistic | core | 0.8308 | nan | nan | nan |
| 676 | LightGBM | +survival | 0.8369 | -0.0015 | -0.0032 | -0.0001 |
| 676 | Logistic | +survival | 0.8336 | 0.0028 | -0.0002 | 0.0061 |
| 676 | LightGBM | +survival+hit_rate | 0.8375 | -0.0009 | -0.0029 | 0.0009 |
| 676 | Logistic | +survival+hit_rate | 0.8366 | 0.0058 | 0.0027 | 0.0090 |
