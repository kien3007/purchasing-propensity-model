# Backtest: chosen `top 75` and compact `top 35` vs core (27)

- `chosen`: mean ROC-AUC 0.8722 vs core 0.8712 (better in 6/7 folds, clean folds 2/3; significant in 0/7); mean BSS 0.3795 vs core 0.3780
- `compact`: mean ROC-AUC 0.8721 vs core 0.8712 (better in 5/7 folds, clean folds 2/3; significant in 0/7); mean BSS 0.3703 vs core 0.3780

Clean folds (after the validation period): [620, 648, 676].

Chosen features (75): `active_weeks_12w`, `baskets_count_60d`, `personal_return_prob_14d`, `shopping_days_28d`, `hist_14d_hit_rate_8w`, `days_since_last_basket`, `baskets_count_90d`, `hist_14d_hit_rate_24w`, `max_gap_90d`, `mean_gap_180d`, `non_gas_baskets_count_30d`, `classification_3`, `baskets_count_30d`, `gap_iqr_180d`, `urgency_ratio`, `days_since_last_perishable`, `baskets_count_180d`, `days_since_last_dairy_eggs`, `classification_1`, `std_basket_spend_90d`, `min_gap_90d`, `n_observed_gaps`, `spend_60d`, `std_trip_hour_90d`, `lifetime_trips_per_week`, `baskets_count_14d`, `std_inter_trip`, `spend_14d`, `days_since_last_produce`, `spend_30d`, `spend_share_90d_produce`, `median_inter_trip`, `frequency_momentum_30_vs_90`, `days_since_first_purchase`, `elapsed_vs_max_gap_180d`, `cv_inter_trip`, `spend_7d`, `trips_ratio_14_vs_90`, `primary_store_mailer_items`, `baskets_count_7d`, `trips_ratio_60_vs_180`, `avg_basket_spend_30d`, `days_since_last_drug_gm`, `days_since_last_primary_store_trip`, `classification_4`, `days_since_last_bakery_deli`, `spend_90d`, `avg_distinct_items_90d`, `spend_share_90d_frozen`, `classification_2`, `perishable_basket_ratio_90d`, `primary_store_display_items`, `last_gap`, `spend_180d`, `gap_trend_last3_vs_median`, `second_last_gap`, `spend_per_item_90d`, `classification_5`, `store_loyalty_index`, `private_label_share_90d`, `spend_share_90d_bakery_deli`, `days_since_last_frozen`, `spend_share_90d_meat_seafood`, `avg_departments_per_basket_90d`, `avg_trip_hour_90d`, `spend_share_90d_drug_gm`, `median_basket_spend_180d`, `spend_trend_30_vs_90`, `coupon_discount_share_90d`, `KID_CATEGORY_DESC`, `coupon_basket_ratio_90d`, `discount_share_90d`, `spend_ratio_30_vs_180`, `perishable_spend_ratio_90d`, `gas_only_trip_ratio_90d`

| test_cutoff | clean_fold | auc_core | bss_core | auc_chosen | bss_chosen | auc_compact | bss_compact | delta_chosen | ci_low_chosen | ci_high_chosen | delta_compact | ci_low_compact | ci_high_compact |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 508 | False | 0.8794 | 0.4022 | 0.8810 | 0.4043 | 0.8810 | 0.4040 | 0.0016 | -0.0006 | 0.0041 | 0.0016 | -0.0007 | 0.0037 |
| 536 | False | 0.8795 | 0.3993 | 0.8798 | 0.3972 | 0.8798 | 0.3986 | 0.0003 | -0.0019 | 0.0025 | 0.0004 | -0.0017 | 0.0026 |
| 564 | False | 0.8826 | 0.4070 | 0.8836 | 0.4095 | 0.8838 | 0.4102 | 0.0011 | -0.0009 | 0.0032 | 0.0012 | -0.0009 | 0.0034 |
| 592 | False | 0.8549 | 0.3360 | 0.8557 | 0.3381 | 0.8547 | 0.3365 | 0.0008 | -0.0014 | 0.0029 | -0.0002 | -0.0024 | 0.0023 |
| 620 | True | 0.8704 | 0.3737 | 0.8724 | 0.3787 | 0.8725 | 0.3145 | 0.0020 | -0.0004 | 0.0046 | 0.0021 | -0.0006 | 0.0047 |
| 648 | True | 0.8606 | 0.3479 | 0.8600 | 0.3478 | 0.8602 | 0.3474 | -0.0005 | -0.0025 | 0.0016 | -0.0004 | -0.0023 | 0.0016 |
| 676 | True | 0.8714 | 0.3800 | 0.8727 | 0.3806 | 0.8726 | 0.3807 | 0.0013 | -0.0010 | 0.0034 | 0.0013 | -0.0008 | 0.0032 |
