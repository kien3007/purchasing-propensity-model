# Lookback length of the feature window (cutoffs unchanged)

Validation = cutoffs 508..592 (LightGBM mean of 3 seeds). Backtest = mean of the 7 rolling folds.

| lookback | train_rows | lgb_val_auc | lr_val_auc | bt_lgb_auc | bt_lgb_bss | bt_lr_auc |
| --- | --- | --- | --- | --- | --- | --- |
| 90 ngày | 55000 | 0.8687 | 0.8664 | 0.8689 | 0.3729 | 0.8667 |
| 180 ngày (cách cũ) | 55000 | 0.8701 | 0.8671 | 0.8704 | 0.3761 | 0.8674 |
| 365 ngày | 55000 | 0.8707 | 0.8671 | 0.8717 | 0.3761 | 0.8677 |
| toàn bộ lịch sử (đang dùng) | 55000 | 0.8702 | 0.8674 | 0.8710 | 0.3744 | 0.8677 |
