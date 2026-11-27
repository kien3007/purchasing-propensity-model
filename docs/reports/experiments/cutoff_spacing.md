# Spacing between training cutoffs (full history, horizon 7)

Validation = cutoffs 501..592; test = 599..704 (shown for transparency); backtest = mean of 7 folds (train cutoffs every `spacing` days).

| spacing | n_train_cutoffs | train_rows | lgb_val_auc | lgb_auc | lgb_bss | lr_val_auc | lr_auc | bt_lgb_auc | bt_lgb_bss | bt_lr_auc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 30 ngày | 10 | 25000 | 0.8389 | 0.8327 | 0.3304 | 0.8347 | 0.8283 | 0.8383 | 0.3347 | 0.8348 |
| 14 ngày | 22 | 55000 | 0.8399 | 0.8335 | 0.3319 | 0.8354 | 0.8287 | 0.8391 | 0.3370 | 0.8349 |
| 7 ngày (= cửa sổ nhãn, đang dùng) | 43 | 107500 | 0.8405 | 0.8339 | 0.3329 | 0.8355 | 0.8287 | 0.8395 | 0.3356 | 0.8351 |
