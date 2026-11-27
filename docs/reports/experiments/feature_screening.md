# Statistical screening of the candidate features (train only)

Train cutoffs only (107,500 rows, 200 features). Reported for transparency; the model-based selection is what decides the production set.

- Near-constant (most frequent value > 99%): 1 features: `active_type_c`.
- Near-duplicate pairs (|Spearman| > 0.95): 106; both members selected in 2, one member in 44, none in 60.
- Agreement between the mutual-information ranking and the LightGBM gain ranking: Spearman 0.38; the top 87 by mutual information share 38/87 features with the selected set.

### Near-duplicate pairs

| feature_a | feature_b | spearman | a_selected | b_selected |
| --- | --- | --- | --- | --- |
| urgency_ratio | elapsed_vs_p90_gap_life | 0.956 | True | False |
| urgency_ratio | elapsed_gap_percentile_life | 0.968 | True | False |
| baskets_count_14d | shopping_days_14d | 0.989 | False | True |
| baskets_count_14d | decayed_trips_hl7 | 0.956 | False | False |
| baskets_count_30d | non_gas_baskets_count_30d | 0.989 | False | False |
| baskets_count_30d | shopping_days_28d | 0.983 | False | True |
| baskets_count_30d | decayed_trips_hl7 | 0.955 | False | False |
| baskets_count_30d | decayed_trips_hl14 | 0.977 | False | False |
| baskets_count_60d | baskets_count_90d | 0.972 | False | False |
| baskets_count_60d | hist_hit_rate_8w | 0.955 | False | True |
| baskets_count_60d | shopping_days_60d | 0.993 | False | False |
| baskets_count_60d | shopping_days_90d | 0.968 | False | False |
| baskets_count_60d | active_weeks_8w | 0.955 | False | False |
| baskets_count_60d | decayed_trips_hl14 | 0.968 | False | False |
| baskets_count_60d | decayed_trips_hl30 | 0.983 | False | True |
| baskets_count_90d | active_weeks_12w | 0.962 | False | False |
| baskets_count_90d | shopping_days_60d | 0.967 | False | False |
| baskets_count_90d | shopping_days_90d | 0.994 | False | False |
| baskets_count_90d | baskets_count_120d | 0.983 | False | False |
| baskets_count_90d | hist_hit_rate_12w | 0.962 | False | False |
| baskets_count_90d | decayed_trips_hl30 | 0.984 | False | True |
| baskets_count_90d | mean_gap_90d | -0.960 | False | True |
| baskets_count_180d | hist_hit_rate_24w | 0.963 | False | False |
| baskets_count_180d | lifetime_trips_per_week | 0.953 | False | False |
| baskets_count_180d | mean_gap_180d | -0.957 | False | False |
| baskets_count_180d | shopping_days_180d | 0.994 | False | True |
| baskets_count_180d | baskets_count_120d | 0.971 | False | False |
| baskets_count_180d | active_weeks_26w | 0.963 | False | False |
| spend_90d | spend_60d | 0.970 | False | True |
| spend_90d | spend_120d | 0.981 | False | True |
| spend_90d | decayed_spend_hl30 | 0.984 | False | False |
| spend_180d | spend_120d | 0.973 | False | True |
| spend_180d | decayed_spend_hl30 | 0.953 | False | False |
| spend_180d | lifetime_spend_per_week | 0.960 | False | True |
| is_targeted_by_active_campaign | active_campaign_count | 0.998 | False | False |
| is_targeted_by_active_campaign | days_until_active_campaign_end | 0.995 | False | False |
| coupon_redemption_count_180d | days_since_last_coupon_redemption | -0.980 | False | False |
| coupon_redemption_count_180d | coupons_redeemed_lifetime | 0.979 | False | False |
| coupon_redemption_count_180d | redemptions_365d | 0.979 | False | False |
| gas_only_trip_ratio_90d | spend_share_90d_gas | 0.986 | False | False |
| gas_only_trip_ratio_90d | gas_only_trips_90d | 0.986 | False | False |
| non_gas_baskets_count_30d | shopping_days_28d | 0.975 | False | True |
| non_gas_baskets_count_30d | decayed_trips_hl14 | 0.966 | False | False |
| non_gas_baskets_count_30d | category_days_30d_grocery_dry | 0.952 | False | True |
| coupon_basket_ratio_90d | coupon_discount_share_90d | 0.983 | False | False |
| days_since_last_coupon_redemption | coupons_redeemed_lifetime | -1.000 | False | False |
| days_since_last_coupon_redemption | redemptions_365d | -1.000 | False | False |
| campaigns_received_180d | campaigns_received_total | 0.988 | False | False |
| campaigns_received_180d | campaign_days_covered_90d | 0.967 | False | False |
| active_campaign_count | days_until_active_campaign_end | 0.995 | False | False |
| personal_return_prob | personal_return_prob_raw | 0.950 | True | True |
| n_observed_gaps | shopping_days_365d | 0.995 | False | False |
| n_observed_gaps | baskets_count_365d | 0.989 | False | False |
| n_observed_gaps | active_weeks_52w | 0.960 | False | False |
| hist_hit_rate_24w | shopping_days_180d | 0.973 | False | True |
| hist_hit_rate_24w | active_weeks_26w | 0.996 | False | False |
| hist_hit_rate_8w | active_weeks_12w | 0.968 | True | False |
| hist_hit_rate_8w | shopping_days_60d | 0.964 | True | False |
| hist_hit_rate_8w | active_weeks_8w | 1.000 | True | False |
| hist_hit_rate_8w | hist_hit_rate_12w | 0.968 | True | False |
| active_weeks_12w | shopping_days_60d | 0.955 | False | False |
| active_weeks_12w | shopping_days_90d | 0.971 | False | False |
| active_weeks_12w | active_weeks_8w | 0.968 | False | False |
| active_weeks_12w | hist_hit_rate_12w | 1.000 | False | False |
| active_weeks_12w | decayed_trips_hl30 | 0.952 | False | True |
| shopping_days_28d | active_weeks_4w | 0.954 | True | False |
| shopping_days_28d | hist_hit_rate_4w | 0.954 | True | False |
| shopping_days_28d | decayed_trips_hl7 | 0.950 | True | False |
| shopping_days_28d | decayed_trips_hl14 | 0.968 | True | False |
| lifetime_trips_per_week | active_week_share_lifetime | 0.958 | False | True |
| days_since_last_gas | days_since_last_gas_trip | 0.994 | False | False |
| spend_share_90d_gas | gas_only_trips_90d | 0.977 | False | False |
| mean_gap_180d | shopping_days_180d | -0.960 | False | True |
| elapsed_vs_max_gap_180d | elapsed_vs_p90_gap_life | 0.954 | True | False |
| baskets_count_7d | shopping_days_7d | 0.989 | True | False |
| spend_60d | decayed_spend_hl30 | 0.981 | True | False |
| trips_ratio_14_vs_90 | days_ratio_14_vs_90 | 0.982 | False | False |
| campaigns_received_total | campaign_days_covered_90d | 0.954 | False | False |
| coupons_redeemed_lifetime | redemptions_365d | 1.000 | False | False |
| shopping_days_60d | shopping_days_90d | 0.974 | False | False |
| shopping_days_60d | active_weeks_8w | 0.964 | False | False |
| shopping_days_60d | hist_hit_rate_12w | 0.955 | False | False |
| shopping_days_60d | decayed_trips_hl14 | 0.962 | False | False |
| shopping_days_60d | decayed_trips_hl30 | 0.977 | False | True |
| shopping_days_90d | baskets_count_120d | 0.977 | False | False |
| shopping_days_90d | hist_hit_rate_12w | 0.971 | False | False |
| shopping_days_90d | decayed_trips_hl30 | 0.979 | False | True |
| shopping_days_90d | mean_gap_90d | -0.967 | False | True |
| shopping_days_180d | baskets_count_120d | 0.968 | True | False |
| shopping_days_180d | active_weeks_26w | 0.974 | True | False |
| shopping_days_365d | baskets_count_365d | 0.994 | False | False |
| shopping_days_365d | active_weeks_52w | 0.961 | False | False |
| shopping_days_365d | hist_hit_rate_52w | 0.958 | False | True |
| baskets_count_120d | decayed_trips_hl30 | 0.976 | False | True |
| baskets_count_120d | mean_gap_90d | -0.965 | False | True |
| spend_120d | decayed_spend_hl30 | 0.976 | True | False |
| spend_365d | lifetime_spend | 0.996 | False | True |
| spend_365d | lifetime_spend_per_week | 0.956 | False | True |
| active_weeks_4w | hist_hit_rate_4w | 1.000 | False | False |
| active_weeks_8w | hist_hit_rate_12w | 0.968 | False | False |
| active_weeks_52w | hist_hit_rate_52w | 0.961 | False | True |
| hist_hit_rate_12w | decayed_trips_hl30 | 0.952 | False | True |
| decayed_trips_hl7 | decayed_trips_hl14 | 0.982 | False | False |
| decayed_trips_hl14 | decayed_trips_hl30 | 0.980 | False | True |
| trips_ratio_7_vs_30 | spend_ratio_7_vs_30 | 0.950 | True | True |
| gap_p75_life | gap_p90_life | 0.951 | False | False |

### Ranking by mutual information (all features)


| feature | group | mutual_info | top_value_share | selected | gain | mi_rank | gain_rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std_inter_trip | core | 0.1939 | 0.0367 | True | 376.1731 | 1 | 51 |
| trips_ratio_60_vs_180 | multi_window_trends | 0.1884 | 0.1186 | True | 410.3440 | 2 | 49 |
| decayed_trips_hl30 | decayed_activity | 0.1877 | 0.0013 | True | 281752.3354 | 3 | 1 |
| max_basket_spend_90d | basket_structure | 0.1865 | 0.0837 | False | 120.0641 | 4 | 115 |
| frequency_momentum_30_vs_90 | core | 0.1859 | 0.1956 | True | 205.5120 | 5 | 90 |
| shopping_days_90d | window_frequency | 0.1840 | 0.0837 | False | nan | 6 | <NA> |
| shopping_days_60d | window_frequency | 0.1834 | 0.1186 | False | nan | 7 | <NA> |
| active_weeks_12w | activity_consistency | 0.1827 | 0.1206 | False | nan | 8 | <NA> |
| lifetime_spend | tenure_more | 0.1820 | 0.0013 | True | 206.0315 | 9 | 88 |
| trips_ratio_30_vs_365 | window_ratios | 0.1819 | 0.1956 | True | 295.2180 | 10 | 63 |
| baskets_count_90d | core | 0.1812 | 0.0837 | False | nan | 11 | <NA> |
| decayed_trips_hl14 | decayed_activity | 0.1811 | 0.0013 | False | nan | 12 | <NA> |
| active_weeks_8w | weekly_activity | 0.1807 | 0.1618 | False | nan | 13 | <NA> |
| baskets_count_60d | core | 0.1802 | 0.1186 | False | nan | 14 | <NA> |
| hist_hit_rate_8w | hit_rate_history | 0.1798 | 0.1618 | True | 83606.7822 | 15 | 2 |
| hist_hit_rate_12w | hit_rate_more | 0.1798 | 0.1206 | False | nan | 16 | <NA> |
| baskets_count_120d | window_frequency | 0.1782 | 0.0621 | False | nan | 17 | <NA> |
| hist_hit_rate_24w | hit_rate_history | 0.1758 | 0.0593 | False | nan | 18 | <NA> |
| std_gap_90d | gap_distribution | 0.1747 | 0.1431 | True | 6644.6573 | 19 | 7 |
| mean_gap_90d | gap_distribution | 0.1738 | 0.0841 | True | 4304.2331 | 20 | 10 |
| shopping_days_28d | activity_consistency | 0.1734 | 0.2058 | True | 29662.7384 | 21 | 4 |
| personal_return_prob | personal_survival | 0.1734 | 0.0101 | True | 42307.0882 | 22 | 3 |
| baskets_count_30d | core | 0.1719 | 0.1956 | False | nan | 23 | <NA> |
| shopping_days_180d | window_frequency | 0.1714 | 0.0349 | True | 2649.8382 | 24 | 18 |
| active_weeks_26w | weekly_activity | 0.1709 | 0.0528 | False | nan | 25 | <NA> |
| days_ratio_14_vs_90 | window_ratios | 0.1701 | 0.3225 | False | 465.3664 | 26 | 44 |
| trips_ratio_14_vs_90 | multi_window_trends | 0.1699 | 0.3225 | False | nan | 27 | <NA> |
| non_gas_baskets_count_30d | gas_trips | 0.1696 | 0.2003 | False | nan | 28 | <NA> |
| spend_120d | window_frequency | 0.1694 | 0.0621 | True | 325.6131 | 29 | 57 |
| spend_90d | core | 0.1685 | 0.0837 | False | nan | 30 | <NA> |
| decayed_trips_hl7 | decayed_activity | 0.1685 | 0.0013 | False | nan | 31 | <NA> |
| spend_60d | multi_window_trends | 0.1675 | 0.1186 | True | 1123.6466 | 32 | 26 |
| spend_365d | window_frequency | 0.1673 | 0.0041 | False | nan | 33 | <NA> |
| baskets_count_180d | core | 0.1666 | 0.0349 | False | nan | 34 | <NA> |
| cv_inter_trip | regularity | 0.1666 | 0.0359 | True | 654.6372 | 35 | 35 |
| spend_180d | core | 0.1664 | 0.0349 | False | nan | 36 | <NA> |
| dow_entropy_180d | weekday_pattern | 0.1649 | 0.0375 | False | 119.5083 | 37 | 116 |
| gap_skew_life | gap_distribution | 0.1642 | 0.0550 | False | 176.4452 | 38 | 96 |
| max_gap_90d | activity_consistency | 0.1636 | 0.0327 | True | 4161.5664 | 39 | 11 |
| mean_gap_180d | gap_dynamics | 0.1631 | 0.0408 | False | nan | 40 | <NA> |
| category_days_30d_grocery_dry | category_activity | 0.1621 | 0.2428 | True | 6155.1317 | 41 | 8 |
| hist_hit_rate_4w | hit_rate_more | 0.1616 | 0.2527 | False | nan | 42 | <NA> |
| active_week_share_lifetime | tenure_more | 0.1614 | 0.0371 | True | 1224.8269 | 43 | 25 |
| active_weeks_4w | weekly_activity | 0.1601 | 0.2527 | False | nan | 44 | <NA> |
| spend_30d | core | 0.1594 | 0.1956 | True | 440.7113 | 45 | 45 |
| elapsed_minus_mean_gap_180d | elapsed_vs_cycle | 0.1553 | 0.0408 | True | 1377.8845 | 46 | 24 |
| decayed_spend_hl30 | decayed_activity | 0.1551 | 0.0013 | False | nan | 47 | <NA> |
| std_trip_hour_90d | shopping_time | 0.1547 | 0.1385 | True | 228.7029 | 48 | 81 |
| hist_hit_rate_52w | hit_rate_more | 0.1522 | 0.0181 | True | 2456.7375 | 49 | 19 |
| personal_return_prob_raw | elapsed_vs_cycle | 0.1497 | 0.1272 | True | 828.6937 | 50 | 30 |
| lifetime_trips_per_week | tenure | 0.1485 | 0.0019 | False | nan | 51 | <NA> |
| store_loyalty_index | core | 0.1480 | 0.1017 | False | 126.1751 | 52 | 113 |
| private_label_share_365d | price_promo | 0.1453 | 0.0143 | False | 155.1414 | 53 | 106 |
| share_gaps_within_h_180d | gap_distribution | 0.1452 | 0.1097 | True | 6667.1156 | 54 | 6 |
| shopping_days_14d | window_frequency | 0.1450 | 0.3225 | True | 1723.2982 | 55 | 20 |
| avg_items_per_basket_30d | basket_more | 0.1448 | 0.1956 | False | 120.3325 | 56 | 114 |
| std_basket_items_90d | basket_more | 0.1447 | 0.1430 | False | 43.6977 | 57 | 136 |
| median_gap_90d | gap_distribution | 0.1435 | 0.0908 | True | 3321.1886 | 58 | 13 |
| last_basket_vs_avg_spend | basket_more | 0.1426 | 0.0165 | True | 493.6948 | 59 | 40 |
| shopping_days_365d | window_frequency | 0.1420 | 0.0229 | False | nan | 60 | <NA> |
| discount_share_365d | price_promo | 0.1413 | 0.0056 | False | 135.7159 | 61 | 109 |
| baskets_count_14d | core | 0.1411 | 0.3225 | False | nan | 62 | <NA> |
| max_gap_365d | gap_distribution | 0.1404 | 0.0217 | True | 272.2531 | 63 | 67 |
| spend_per_item_90d | basket_structure | 0.1404 | 0.0837 | False | 261.4523 | 64 | 74 |
| std_trip_hour_365d | time_more | 0.1403 | 0.0203 | True | 225.4058 | 65 | 82 |
| baskets_count_365d | window_frequency | 0.1400 | 0.0215 | False | 168.1844 | 66 | 101 |
| n_observed_gaps | personal_survival | 0.1394 | 0.0226 | False | nan | 67 | <NA> |
| mean_trips_per_active_week_26w | weekly_activity | 0.1394 | 0.1424 | True | 717.4667 | 68 | 32 |
| discount_share_30d | price_promo | 0.1394 | 0.2224 | True | 970.7642 | 69 | 29 |
| aov_365d | basket_more | 0.1388 | 0.0041 | False | 158.2203 | 70 | 104 |
| aov_ratio_30_vs_365 | window_ratios | 0.1383 | 0.1915 | True | 488.8970 | 71 | 41 |
| avg_distinct_items_90d | basket_structure | 0.1380 | 0.0837 | True | 330.7467 | 72 | 56 |
| avg_departments_per_basket_90d | category_breadth | 0.1375 | 0.0837 | True | 296.7910 | 73 | 61 |
| perishable_spend_ratio_30d | price_promo | 0.1374 | 0.2533 | False | 163.0251 | 74 | 102 |
| avg_items_per_basket_90d | core | 0.1367 | 0.0837 | False | 72.1218 | 75 | 131 |
| perishable_basket_ratio_90d | core | 0.1366 | 0.1663 | True | 300.6407 | 76 | 60 |
| trips_ratio_7_vs_30 | window_ratios | 0.1355 | 0.4731 | True | 176.1032 | 77 | 97 |
| longest_inactive_week_streak_26w | weekly_activity | 0.1349 | 0.1423 | False | 40.6947 | 78 | 138 |
| std_basket_spend_90d | basket_structure | 0.1341 | 0.1389 | False | 95.0377 | 79 | 125 |
| n_categories_30d | category_activity | 0.1339 | 0.2755 | False | 1699.8216 | 80 | 21 |
| dept_breadth_30d | dept_breadth_more | 0.1335 | 0.1956 | False | 15.2501 | 81 | 145 |
| spend_ratio_90_vs_365 | window_ratios | 0.1333 | 0.0837 | False | 180.0482 | 82 | 94 |
| expected_days_to_next_trip | elapsed_vs_cycle | 0.1331 | 0.1272 | True | 7380.2857 | 83 | 5 |
| perishable_spend_ratio_90d | basket_mix | 0.1322 | 0.1179 | False | 113.6737 | 84 | 120 |
| avg_items_per_basket_365d | basket_more | 0.1321 | 0.0053 | False | 114.5981 | 85 | 119 |
| spend_share_90d_grocery_dry | category_spend_share | 0.1320 | 0.1105 | False | 137.3208 | 86 | 108 |
| private_label_share_90d | basket_mix | 0.1320 | 0.1163 | True | 293.7685 | 87 | 64 |
| avg_basket_spend_30d | basket_structure | 0.1319 | 0.1956 | False | 73.5179 | 88 | 129 |
| spend_trend_30_vs_90 | spend_trend | 0.1317 | 0.1956 | True | 264.9642 | 89 | 72 |
| discount_share_90d | spend_trend | 0.1316 | 0.0969 | False | 72.3484 | 90 | 130 |
| elapsed_vs_median_gap_90d | elapsed_vs_cycle | 0.1314 | 0.1504 | True | 3336.1048 | 91 | 12 |
| aov_90d | core | 0.1313 | 0.0837 | False | 39.6701 | 92 | 139 |
| active_weeks_52w | weekly_activity | 0.1309 | 0.0300 | False | nan | 93 | <NA> |
| avg_trip_hour_90d | shopping_time | 0.1308 | 0.0837 | False | 159.8220 | 94 | 103 |
| share_gaps_within_h_life | gap_distribution | 0.1307 | 0.0619 | True | 540.5505 | 95 | 37 |
| spend_ratio_30_vs_180 | multi_window_trends | 0.1295 | 0.1956 | True | 423.8631 | 96 | 48 |
| category_days_30d_dairy_eggs | category_activity | 0.1290 | 0.3503 | True | 797.5423 | 97 | 31 |
| dept_breadth_90d | category_breadth | 0.1281 | 0.1104 | False | 61.0048 | 98 | 134 |
| gap_p90_life | gap_distribution | 0.1281 | 0.0331 | False | 668.5507 | 99 | 34 |
| spend_share_90d_dairy_eggs | category_spend_share | 0.1281 | 0.1861 | True | 194.5309 | 100 | 93 |
| top_dow_share_180d | weekday_pattern | 0.1274 | 0.0766 | False | 115.6491 | 101 | 117 |
| spend_share_90d_bakery_deli | category_spend_share | 0.1258 | 0.1887 | False | 100.9106 | 102 | 123 |
| lifetime_spend_per_week | tenure_more | 0.1252 | 0.0013 | True | 196.1255 | 103 | 91 |
| urgency_ratio | core | 0.1248 | 0.1505 | True | 3044.6190 | 104 | 14 |
| evening_trip_share_90d | shopping_time | 0.1247 | 0.1677 | False | 175.5802 | 105 | 98 |
| spend_share_90d_drug_gm | category_spend_share | 0.1239 | 0.1751 | False | 82.1270 | 106 | 127 |
| gap_iqr_180d | gap_dynamics | 0.1237 | 0.0708 | True | 1482.9285 | 107 | 22 |
| spend_14d | multi_window_trends | 0.1236 | 0.3225 | False | 177.8343 | 108 | 95 |
| morning_trip_share_90d | shopping_time | 0.1235 | 0.2821 | False | 99.7029 | 109 | 124 |
| spend_share_90d_meat_seafood | category_spend_share | 0.1221 | 0.2229 | True | 214.1551 | 110 | 85 |
| current_active_week_streak | weekly_activity | 0.1213 | 0.4731 | True | 371.3073 | 111 | 53 |
| category_days_30d_bakery_deli | category_activity | 0.1211 | 0.3664 | True | 374.6228 | 112 | 52 |
| spend_share_90d_frozen | category_spend_share | 0.1211 | 0.2459 | True | 205.6271 | 113 | 89 |
| gap_p75_life | gap_distribution | 0.1207 | 0.0604 | False | nan | 114 | <NA> |
| small_basket_ratio_90d | basket_structure | 0.1207 | 0.2668 | False | 76.1535 | 115 | 128 |
| days_since_last_grocery_dry | category_recency | 0.1200 | 0.1191 | False | 316.6606 | 116 | 59 |
| days_since_last_basket | core | 0.1199 | 0.1505 | True | 2811.5024 | 117 | 16 |
| elapsed_vs_p90_gap_life | elapsed_vs_cycle | 0.1186 | 0.1504 | False | nan | 118 | <NA> |
| category_days_30d_drug_gm | category_activity | 0.1185 | 0.3582 | False | 66.4824 | 119 | 132 |
| days_since_last_perishable | core | 0.1172 | 0.1106 | True | 2948.5412 | 120 | 15 |
| spend_share_90d_produce | category_spend_share | 0.1169 | 0.2314 | True | 481.0384 | 121 | 42 |
| n_categories_90d | category_activity | 0.1168 | 0.4021 | True | 356.9982 | 122 | 54 |
| elapsed_vs_max_gap_180d | gap_dynamics | 0.1165 | 0.1504 | True | 600.8504 | 123 | 36 |
| primary_store_trip_share_90d | store_network | 0.1139 | 0.3165 | False | 129.8028 | 124 | 110 |
| days_since_last_dairy_eggs | category_recency | 0.1103 | 0.0726 | True | 2751.0104 | 125 | 17 |
| category_days_30d_meat_seafood | category_activity | 0.1079 | 0.4024 | False | 61.4065 | 126 | 133 |
| avg_trip_hour_365d | time_more | 0.1077 | 0.0136 | False | 210.4306 | 127 | 87 |
| category_days_30d_produce | category_activity | 0.1057 | 0.4118 | True | 217.9847 | 128 | 84 |
| median_inter_trip | core | 0.1057 | 0.1041 | False | nan | 129 | <NA> |
| shopping_days_7d | window_frequency | 0.1056 | 0.4731 | False | nan | 130 | <NA> |
| baskets_count_7d | multi_window_trends | 0.1054 | 0.4731 | True | 256.6373 | 131 | 76 |
| category_days_30d_frozen | category_activity | 0.1040 | 0.4380 | True | 268.6821 | 132 | 69 |
| days_since_last_drug_gm | category_recency | 0.1033 | 0.0739 | True | 231.4365 | 133 | 78 |
| days_since_last_primary_store_trip | store_network | 0.1033 | 0.1103 | False | 115.6020 | 134 | 118 |
| n_stores_30d | store_more | 0.1023 | 0.4340 | False | 102.5273 | 135 | 122 |
| days_since_last_bakery_deli | category_recency | 0.1019 | 0.0681 | True | 265.0162 | 136 | 71 |
| large_basket_ratio_90d | basket_more | 0.1010 | 0.3990 | False | 43.4180 | 137 | 137 |
| spend_ratio_7_vs_30 | window_ratios | 0.1008 | 0.4731 | True | 536.8551 | 138 | 38 |
| days_since_last_produce | category_recency | 0.0969 | 0.0606 | True | 676.3678 | 139 | 33 |
| median_basket_spend_180d | basket_structure | 0.0964 | 0.0349 | True | 224.0230 | 140 | 83 |
| elapsed_gap_percentile_life | elapsed_vs_cycle | 0.0953 | 0.1872 | False | nan | 141 | <NA> |
| days_since_last_meat_seafood | category_recency | 0.0943 | 0.0654 | True | 383.7798 | 142 | 50 |
| days_since_last_frozen | category_recency | 0.0937 | 0.0746 | True | 230.0994 | 143 | 79 |
| hist_hit_rate_trend_8w_vs_52w | hit_rate_more | 0.0921 | 0.0229 | True | 427.1843 | 144 | 47 |
| gap_trend_last3_vs_median | gap_dynamics | 0.0889 | 0.0820 | True | 257.7891 | 145 | 75 |
| primary_store_trip_share_365d | store_more | 0.0885 | 0.1826 | True | 252.8665 | 146 | 77 |
| dept_breadth_365d | dept_breadth_more | 0.0884 | 0.1177 | False | 36.7845 | 147 | 142 |
| spend_7d | multi_window_trends | 0.0882 | 0.4731 | True | 318.1243 | 148 | 58 |
| last_basket_spend | basket_more | 0.0838 | 0.0059 | True | 287.9099 | 149 | 65 |
| coupon_basket_ratio_365d | price_promo | 0.0823 | 0.4453 | False | 155.8156 | 150 | 105 |
| n_stores_90d | store_network | 0.0733 | 0.3165 | False | 30.4254 | 151 | 143 |
| last_gap | activity_consistency | 0.0723 | 0.1246 | True | 266.2213 | 152 | 70 |
| weekly_spend_slope_12w | trend_slopes | 0.0700 | 0.0890 | False | 126.5819 | 153 | 112 |
| coupon_basket_ratio_90d | coupon_campaign | 0.0699 | 0.6620 | False | 154.3677 | 154 | 107 |
| weekly_trips_slope_12w | trend_slopes | 0.0673 | 0.0966 | False | 468.9304 | 155 | 43 |
| weekly_trips_slope_26w | trend_slopes | 0.0643 | 0.0352 | True | 264.6517 | 156 | 73 |
| second_last_gap | gap_dynamics | 0.0627 | 0.1270 | True | 213.3056 | 157 | 86 |
| coupon_discount_share_90d | basket_structure | 0.0575 | 0.6620 | False | nan | 158 | <NA> |
| classification_3 | core | 0.0548 | 0.6796 | True | 4856.1016 | 159 | 9 |
| classification_1 | core | 0.0547 | 0.6796 | True | 1462.4835 | 160 | 23 |
| classification_4 | core | 0.0547 | 0.6796 | True | 504.0271 | 161 | 39 |
| KID_CATEGORY_DESC | core | 0.0546 | 0.6796 | True | 1018.3639 | 162 | 28 |
| classification_5 | core | 0.0545 | 0.6796 | True | 196.0664 | 163 | 92 |
| HOMEOWNER_DESC | core | 0.0545 | 0.6796 | False | 58.9330 | 164 | 135 |
| classification_2 | core | 0.0545 | 0.6796 | False | 4.4927 | 165 | 148 |
| new_store_trip_share_90d | store_more | 0.0520 | 0.6124 | True | 169.1219 | 166 | 100 |
| gas_only_trip_ratio_90d | gas_trips | 0.0517 | 0.7340 | False | 38.0872 | 167 | 140 |
| min_gap_90d | gap_dynamics | 0.0494 | 0.5008 | True | 430.6828 | 168 | 46 |
| days_since_last_gas_trip | price_promo | 0.0484 | 0.6006 | False | nan | 169 | <NA> |
| days_since_last_gas | category_recency | 0.0483 | 0.5971 | False | 36.8990 | 170 | 141 |
| n_stores_180d | store_network | 0.0480 | 0.2416 | False | 14.8402 | 171 | 146 |
| spend_share_90d_gas | category_spend_share | 0.0465 | 0.7307 | False | nan | 172 | <NA> |
| gas_only_trips_90d | price_promo | 0.0445 | 0.7340 | False | nan | 173 | <NA> |
| days_since_last_other_store_trip | store_more | 0.0411 | 0.1800 | True | 175.3490 | 174 | 99 |
| days_since_last_campaign_start | campaign_history | 0.0317 | 0.7310 | False | 127.8057 | 175 | 111 |
| campaign_days_covered_90d | campaign_more | 0.0274 | 0.7482 | False | nan | 176 | <NA> |
| campaigns_received_180d | coupon_campaign | 0.0264 | 0.7366 | False | nan | 177 | <NA> |
| n_long_gaps_365d | gap_distribution | 0.0238 | 0.1633 | True | 269.5123 | 178 | 68 |
| campaigns_received_total | campaign_history | 0.0238 | 0.7310 | False | 4.0830 | 179 | 149 |
| new_depts_90d | dept_breadth_more | 0.0221 | 0.4378 | False | 112.3536 | 180 | 121 |
| is_targeted_by_active_campaign | core | 0.0219 | 0.8436 | False | nan | 181 | <NA> |
| active_campaign_count | coupon_campaign | 0.0208 | 0.8436 | False | 0.0000 | 182 | 153 |
| days_since_last_campaign_end | campaign_history | 0.0207 | 0.8091 | False | 85.2239 | 183 | 126 |
| type_a_campaigns_received_total | campaign_history | 0.0201 | 0.7645 | False | 18.4853 | 184 | 144 |
| days_until_active_campaign_end | coupon_campaign | 0.0183 | 0.8436 | False | nan | 185 | <NA> |
| days_since_last_coupon_redemption | coupon_campaign | 0.0180 | 0.9658 | False | nan | 186 | <NA> |
| last_basket_items | basket_more | 0.0162 | 0.0869 | True | 285.6028 | 187 | 66 |
| type_b_campaigns_received_total | campaign_more | 0.0141 | 0.8903 | False | 0.0000 | 188 | 153 |
| active_type_a | campaign_more | 0.0138 | 0.8879 | False | 0.0000 | 189 | 153 |
| primary_store_display_items | causal_store | 0.0096 | 0.0531 | False | 340.3918 | 190 | 55 |
| coupon_redemption_count_180d | core | 0.0081 | 0.9672 | False | 0.0000 | 191 | 153 |
| primary_store_mailer_items | causal_store | 0.0078 | 0.0301 | True | 1064.4980 | 192 | 27 |
| active_type_b | campaign_more | 0.0072 | 0.9455 | False | 3.9639 | 193 | 150 |
| coupons_redeemed_lifetime | campaign_history | 0.0062 | 0.9658 | False | nan | 194 | <NA> |
| redemptions_365d | price_promo | 0.0061 | 0.9658 | False | nan | 195 | <NA> |
| active_type_c | campaign_more | 0.0020 | 0.9951 | False | nan | 196 | <NA> |
| days_since_first_purchase | tenure | 0.0018 | 0.0038 | False | 296.0379 | 197 | 62 |
| cutoff_week_of_year | tenure_more | 0.0017 | 0.0233 | True | 230.0264 | 198 | 80 |
| type_c_campaigns_received_total | campaign_more | 0.0011 | 0.9851 | False | 0.0000 | 199 | 153 |
| holiday_days_in_window | calendar | 0.0000 | 0.8837 | False | 9.3664 | 200 | 147 |
