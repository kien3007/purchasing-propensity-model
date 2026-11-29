> **Lưu ý (lịch sử):** thí nghiệm chạy trên bộ 45 đặc trưng của phiên bản trước, chưa chạy lại với bộ 186 đặc trưng hiện tại.

# Spacing between training cutoffs (full history, horizon 7)

Validation = cutoffs 501..592; test = 599..704 (shown for transparency); backtest = mean of 7 folds (train cutoffs every `spacing` days).

| spacing | n_train_cutoffs | train_rows | lgb_val_auc | lgb_auc | lgb_bss | lr_val_auc | lr_auc | bt_lgb_auc | bt_lgb_bss | bt_lr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 ngày | 10 | 25000 | 0.8411 | 0.8350 | 0.3350 | 0.8382 | 0.8334 | 0.8408 | 0.3405 | 0.8394 |
| 14 ngày | 22 | 55000 | 0.8418 | 0.8351 | 0.3349 | 0.8391 | 0.8336 | 0.8409 | 0.3439 | 0.8395 |
| 7 ngày (= cửa sổ nhãn, đang dùng) | 43 | 107500 | 0.8423 | 0.8356 | 0.3363 | 0.8392 | 0.8338 | 0.8412 | 0.3453 | 0.8397 |
