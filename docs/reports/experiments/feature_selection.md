# Feature selection over 104 candidate features (validation cutoffs)

Core: 0.8702. Best on validation: `top 75` (75 features, 0.8716, +0.0014). **Chosen** = best. Compact reference (smallest set within 0.0002 of the best): `top 35` (35 features, 0.8715, +0.0013). Greedy threshold: 0.0003.

Top 35 features by gain (LightGBM on all candidates):

| index | gain | share_pct | group |
| --- | --- | --- | --- |
| active_weeks_12w | 111289.0 | 37.0 | activity_consistency |
| baskets_count_60d | 34640.4 | 11.5 | core |
| personal_return_prob_14d | 27363.8 | 9.1 | personal_survival |
| shopping_days_28d | 25412.1 | 8.5 | activity_consistency |
| hist_14d_hit_rate_8w | 12808.4 | 4.3 | hit_rate_history |
| days_since_last_basket | 12424.9 | 4.1 | core |
| baskets_count_90d | 12346.8 | 4.1 | core |
| hist_14d_hit_rate_24w | 6295.5 | 2.1 | hit_rate_history |
| max_gap_90d | 5974.3 | 2.0 | activity_consistency |
| mean_gap_180d | 4413.6 | 1.5 | gap_dynamics |
| non_gas_baskets_count_30d | 3660.3 | 1.2 | gas_trips |
| classification_3 | 3538.0 | 1.2 | core |
| baskets_count_30d | 2999.5 | 1.0 | core |
| gap_iqr_180d | 2445.9 | 0.8 | gap_dynamics |
| urgency_ratio | 2341.3 | 0.8 | core |
| days_since_last_perishable | 2234.5 | 0.7 | core |
| baskets_count_180d | 2115.4 | 0.7 | core |
| days_since_last_dairy_eggs | 1769.7 | 0.6 | category_recency |
| classification_1 | 1744.5 | 0.6 | core |
| std_basket_spend_90d | 1389.9 | 0.5 | basket_structure |
| min_gap_90d | 1241.3 | 0.4 | gap_dynamics |
| n_observed_gaps | 1176.1 | 0.4 | personal_survival |
| spend_60d | 1120.4 | 0.4 | multi_window_trends |
| std_trip_hour_90d | 1057.6 | 0.4 | shopping_time |
| lifetime_trips_per_week | 930.1 | 0.3 | tenure |
| baskets_count_14d | 906.5 | 0.3 | core |
| std_inter_trip | 852.0 | 0.3 | core |
| spend_14d | 647.2 | 0.2 | multi_window_trends |
| days_since_last_produce | 637.9 | 0.2 | category_recency |
| spend_30d | 598.2 | 0.2 | core |
| spend_share_90d_produce | 560.2 | 0.2 | category_spend_share |
| median_inter_trip | 535.7 | 0.2 | core |
| frequency_momentum_30_vs_90 | 519.3 | 0.2 | core |
| days_since_first_purchase | 500.0 | 0.2 | tenure |
| elapsed_vs_max_gap_180d | 473.4 | 0.2 | gap_dynamics |

| method | config | n_features | val_roc_auc | delta_vs_core |
| --- | --- | --- | --- | --- |
| baseline | core (27) | 27 | 0.8702 | 0.0000 |
| baseline | all (104) | 104 | 0.8715 | 0.0013 |
| top-k gain | top 10 | 10 | 0.8683 | -0.0019 |
| top-k gain | top 15 | 15 | 0.8709 | 0.0008 |
| top-k gain | top 20 | 20 | 0.8707 | 0.0005 |
| top-k gain | top 27 | 27 | 0.8711 | 0.0009 |
| top-k gain | top 35 | 35 | 0.8715 | 0.0013 |
| top-k gain | top 50 | 50 | 0.8714 | 0.0012 |
| top-k gain | top 75 | 75 | 0.8716 | 0.0014 |
| greedy | core + ... + activity_consistency | 31 | 0.8709 | 0.0007 |
| greedy | core + ... + gap_dynamics | 37 | 0.8712 | 0.0010 |
