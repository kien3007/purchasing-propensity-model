# Lookback length of the feature window (cutoffs unchanged)

Validation = cutoffs 501..592 (LightGBM mean of 3 seeds). Backtest = mean of the 7 rolling folds.

| lookback | train_rows | lgb_val_auc | lr_val_auc | bt_lgb_auc | bt_lgb_bss | bt_lr_auc |
| --- | --- | --- | --- | --- | --- | --- |
| 90 ngày | 107500 | 0.8397 | 0.8352 | 0.8384 | 0.3397 | 0.8344 |
| 180 ngày (cách cũ) | 107500 | 0.8407 | 0.8357 | 0.8393 | 0.3424 | 0.8348 |
| 365 ngày | 107500 | 0.8408 | 0.8354 | 0.8399 | 0.3409 | 0.8350 |
| toàn bộ lịch sử (đang dùng) | 107500 | 0.8405 | 0.8355 | 0.8395 | 0.3356 | 0.8351 |
