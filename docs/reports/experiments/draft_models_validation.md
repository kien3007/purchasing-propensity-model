# Draft models: full pool vs filtered set (validation)

Logistic Regression C = 1; LightGBM library defaults with early stopping on validation.

| model | features | val_roc_auc | val_bss |
| --- | --- | --- | --- |
| Logistic_Regression (C=1) | pool (254) | 0.8393 | 0.3440 |
| LightGBM (library defaults) | pool (254) | 0.8419 | 0.3496 |
| Logistic_Regression (C=1) | filtered (186) | 0.8394 | 0.3439 |
| LightGBM (library defaults) | filtered (186) | 0.8419 | 0.3496 |
