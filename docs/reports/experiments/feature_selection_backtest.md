> **Lưu ý (lịch sử):** so sánh bộ 45 với bộ 200 của phiên bản trước; mô hình hiện tại dùng 186 đặc trưng (`full_pool_selection.md`).

# Backtest: chosen `top 50 minus non-helpful` (45 features) vs all 200 features

- ROC-AUC: chosen 0.8411 vs all 0.8415 (mean difference -0.0004; chosen better in 1/7 folds, clean folds 0/3; 95% CI contains 0 in 7/7 folds)
- Brier Skill Score: chosen 0.3427 vs all 0.3438

Clean folds (after the validation period): [620, 648, 676].

Chosen features (45): `decayed_trips_hl30`, `hist_hit_rate_8w`, `personal_return_prob`, `shopping_days_28d`, `expected_days_to_next_trip`, `shopping_days_180d`, `share_gaps_within_h_180d`, `std_gap_90d`, `category_days_30d_grocery_dry`, `classification_3`, `max_gap_90d`, `mean_gap_90d`, `elapsed_vs_median_gap_90d`, `days_since_last_basket`, `median_gap_90d`, `urgency_ratio`, `hist_hit_rate_52w`, `days_since_last_dairy_eggs`, `shopping_days_14d`, `gap_iqr_180d`, `classification_1`, `spend_60d`, `elapsed_minus_mean_gap_180d`, `primary_store_mailer_items`, `KID_CATEGORY_DESC`, `cv_inter_trip`, `category_days_30d_dairy_eggs`, `mean_trips_per_active_week_26w`, `gap_p90_life`, `elapsed_vs_max_gap_180d`, `spend_30d`, `spend_ratio_7_vs_30`, `days_since_last_produce`, `last_basket_vs_avg_spend`, `aov_ratio_30_vs_365`, `classification_4`, `spend_share_90d_produce`, `share_gaps_within_h_life`, `spend_120d`, `hist_hit_rate_trend_8w_vs_52w`, `personal_return_prob_raw`, `days_ratio_14_vs_90`, `weekly_trips_slope_12w`, `trips_ratio_60_vs_180`, `spend_ratio_30_vs_180`

| test_cutoff | clean_fold | auc_chosen | bss_chosen | auc_all | bss_all | delta | ci_low | ci_high |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 508 | False | 0.8524 | 0.3707 | 0.8521 | 0.3697 | 0.0003 | -0.0005 | 0.0013 |
| 536 | False | 0.8488 | 0.3626 | 0.8492 | 0.3632 | -0.0004 | -0.0016 | 0.0006 |
| 564 | False | 0.8481 | 0.3581 | 0.8481 | 0.3583 | -0.0000 | -0.0008 | 0.0009 |
| 592 | False | 0.8269 | 0.3163 | 0.8275 | 0.3172 | -0.0005 | -0.0016 | 0.0004 |
| 620 | True | 0.8384 | 0.3411 | 0.8385 | 0.3415 | -0.0001 | -0.0010 | 0.0007 |
| 648 | True | 0.8339 | 0.3058 | 0.8349 | 0.3102 | -0.0009 | -0.0021 | 0.0002 |
| 676 | True | 0.8394 | 0.3444 | 0.8403 | 0.3463 | -0.0009 | -0.0021 | 0.0003 |
