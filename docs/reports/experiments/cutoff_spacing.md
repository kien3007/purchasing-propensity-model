# Spacing between training cutoffs (lookback 180, horizon 14)

Validation = cutoffs 508..592; test = 606..690 (shown for transparency); backtest = mean of 7 folds (train cutoffs every `spacing` days).

| spacing | n_train_cutoffs | train_rows | lgb_val_auc | lgb_auc | lgb_bss | lr_val_auc | lr_auc | bt_lgb_auc | bt_lgb_bss | bt_lr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 ngày (cách cũ) | 10 | 25000 | 0.8698 | 0.8635 | 0.3618 | 0.8667 | 0.8596 | 0.8709 | 0.3771 | 0.8670 |
| 14 ngày (= cửa sổ nhãn, đang dùng) | 22 | 55000 | 0.8702 | 0.8646 | 0.3648 | 0.8674 | 0.8600 | 0.8710 | 0.3744 | 0.8677 |
| 7 ngày | 43 | 107500 | 0.8704 | 0.8648 | 0.3647 | 0.8673 | 0.8600 | 0.8712 | 0.3755 | 0.8676 |
