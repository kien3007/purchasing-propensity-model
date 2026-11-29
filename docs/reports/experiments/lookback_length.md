> **Lưu ý (lịch sử):** thí nghiệm chạy trên bộ 45 đặc trưng của phiên bản trước, chưa chạy lại với bộ 186 đặc trưng hiện tại.

# Lookback length of the feature window (cutoffs unchanged)

Validation = cutoffs 501..592 (LightGBM mean of 3 seeds). Backtest = mean of the 7 rolling folds.

| lookback | train_rows | lgb_val_auc | lr_val_auc | bt_lgb_auc | bt_lgb_bss | bt_lr_auc |
| --- | --- | --- | --- | --- | --- | --- |
| 90 ngày | 107500 | 0.8402 | 0.8375 | 0.8389 | 0.3417 | 0.8375 |
| 180 ngày (cách cũ) | 107500 | 0.8416 | 0.8388 | 0.8403 | 0.3447 | 0.8389 |
| 365 ngày | 107500 | 0.8423 | 0.8393 | 0.8411 | 0.3445 | 0.8398 |
| toàn bộ lịch sử (đang dùng) | 107500 | 0.8423 | 0.8392 | 0.8412 | 0.3453 | 0.8397 |
