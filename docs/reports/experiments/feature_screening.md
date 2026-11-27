# Statistical screening of the candidate features (train only)

Train cutoffs only (107,500 rows, 200 features). Reported for transparency; the model-based selection is what decides the production set.

- Near-constant (most frequent value > 99%): 1 features: `active_type_c`.
- Near-duplicate pairs (|Spearman| > 0.95): 107; both members selected in 1, one member in 42, none in 64.
- Agreement between the mutual-information ranking and the LightGBM gain ranking: Spearman 0.39; the top 45 by mutual information share 15/45 features with the selected set.

### Near-duplicate pairs

| feature_a | feature_b | spearman | a_selected | b_selected |
| --- | --- | --- | --- | --- |
| median_inter_trip | median_gap_365d | 0.993 | False | False |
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
| spend_180d | lifetime_spend_per_week | 0.960 | False | False |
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
| lifetime_trips_per_week | active_week_share_lifetime | 0.958 | False | False |
| days_since_last_gas | days_since_last_gas_trip | 0.994 | False | False |
| spend_share_90d_gas | gas_only_trips_90d | 0.977 | False | False |
| mean_gap_180d | shopping_days_180d | -0.960 | False | True |
| elapsed_vs_max_gap_180d | elapsed_vs_p90_gap_life | 0.954 | True | False |
| baskets_count_7d | shopping_days_7d | 0.989 | False | False |
| spend_60d | decayed_spend_hl30 | 0.981 | True | False |
| trips_ratio_14_vs_90 | days_ratio_14_vs_90 | 0.982 | False | True |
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
| spend_365d | lifetime_spend | 0.996 | False | False |
| spend_365d | lifetime_spend_per_week | 0.956 | False | False |
| active_weeks_4w | hist_hit_rate_4w | 1.000 | False | False |
| active_weeks_8w | hist_hit_rate_12w | 0.968 | False | False |
| active_weeks_52w | hist_hit_rate_52w | 0.961 | False | True |
| hist_hit_rate_12w | decayed_trips_hl30 | 0.952 | False | True |
| decayed_trips_hl7 | decayed_trips_hl14 | 0.982 | False | False |
| decayed_trips_hl14 | decayed_trips_hl30 | 0.980 | False | True |
| trips_ratio_7_vs_30 | spend_ratio_7_vs_30 | 0.950 | False | True |
| gap_p75_life | gap_p90_life | 0.951 | False | True |

### Ranking by mutual information (all features)


| feature | group | mutual_info | top_value_share | selected | gain | mi_rank | gain_rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std_inter_trip | base_recency_cycle | 0.1939 | 0.0367 | False | 284.7946 | 1 | 72 |
| trips_ratio_60_vs_180 | multi_window_trends | 0.1884 | 0.1186 | True | 459.4522 | 2 | 48 |
| decayed_trips_hl30 | decayed_activity | 0.1877 | 0.0013 | True | 272082.4444 | 3 | 1 |
| max_basket_spend_90d | basket_structure | 0.1865 | 0.0837 | False | 139.8823 | 4 | 112 |
| frequency_momentum_30_vs_90 | base_frequency | 0.1859 | 0.1956 | False | 252.8087 | 5 | 84 |
| shopping_days_90d | window_frequency | 0.1840 | 0.0837 | False | nan | 6 | <NA> |
| shopping_days_60d | window_frequency | 0.1834 | 0.1186 | False | nan | 7 | <NA> |
| active_weeks_12w | activity_consistency | 0.1827 | 0.1206 | False | nan | 8 | <NA> |
| trips_ratio_30_vs_365 | window_ratios | 0.1819 | 0.1956 | False | 347.3631 | 9 | 57 |
| baskets_count_90d | base_frequency | 0.1812 | 0.0837 | False | nan | 10 | <NA> |
| decayed_trips_hl14 | decayed_activity | 0.1811 | 0.0013 | False | nan | 11 | <NA> |
| lifetime_spend | tenure_more | 0.1810 | 0.0013 | False | 207.4372 | 12 | 91 |
| active_weeks_8w | weekly_activity | 0.1807 | 0.1618 | False | nan | 13 | <NA> |
| baskets_count_60d | base_frequency | 0.1802 | 0.1186 | False | nan | 14 | <NA> |
| hist_hit_rate_8w | hit_rate_history | 0.1798 | 0.1618 | True | 85774.3710 | 15 | 2 |
| hist_hit_rate_12w | hit_rate_more | 0.1798 | 0.1206 | False | nan | 16 | <NA> |
| baskets_count_120d | window_frequency | 0.1782 | 0.0621 | False | nan | 17 | <NA> |
| hist_hit_rate_24w | hit_rate_history | 0.1758 | 0.0593 | False | nan | 18 | <NA> |
| std_gap_90d | gap_distribution | 0.1747 | 0.1431 | True | 6779.1304 | 19 | 8 |
| mean_gap_90d | gap_distribution | 0.1738 | 0.0841 | True | 4165.5149 | 20 | 12 |
| shopping_days_28d | activity_consistency | 0.1734 | 0.2058 | True | 30118.6304 | 21 | 4 |
| personal_return_prob | personal_survival | 0.1734 | 0.0101 | True | 41987.5408 | 22 | 3 |
| baskets_count_30d | base_frequency | 0.1719 | 0.1956 | False | nan | 23 | <NA> |
| shopping_days_180d | window_frequency | 0.1714 | 0.0349 | True | 7895.7505 | 24 | 6 |
| active_weeks_26w | weekly_activity | 0.1709 | 0.0528 | False | nan | 25 | <NA> |
| days_ratio_14_vs_90 | window_ratios | 0.1701 | 0.3225 | True | 464.0180 | 26 | 46 |
| trips_ratio_14_vs_90 | multi_window_trends | 0.1699 | 0.3225 | False | nan | 27 | <NA> |
| non_gas_baskets_count_30d | gas_trips | 0.1696 | 0.2003 | False | nan | 28 | <NA> |
| spend_120d | window_frequency | 0.1694 | 0.0621 | True | 487.3968 | 29 | 43 |
| spend_90d | base_spend_basket | 0.1685 | 0.0837 | False | nan | 30 | <NA> |
| decayed_trips_hl7 | decayed_activity | 0.1685 | 0.0013 | False | nan | 31 | <NA> |
| dow_entropy_180d | weekday_pattern | 0.1681 | 0.0375 | False | 130.4750 | 32 | 116 |
| spend_60d | multi_window_trends | 0.1675 | 0.1186 | True | 1277.5514 | 33 | 24 |
| spend_365d | window_frequency | 0.1673 | 0.0041 | False | nan | 34 | <NA> |
| baskets_count_180d | base_frequency | 0.1666 | 0.0349 | False | nan | 35 | <NA> |
| cv_inter_trip | regularity | 0.1666 | 0.0359 | True | 777.7941 | 36 | 30 |
| spend_180d | base_spend_basket | 0.1664 | 0.0349 | False | nan | 37 | <NA> |
| category_days_30d_grocery_dry | category_activity | 0.1648 | 0.2428 | True | 6223.0486 | 38 | 9 |
| gap_skew_life | gap_distribution | 0.1640 | 0.0550 | False | 220.4476 | 39 | 90 |
| max_gap_90d | activity_consistency | 0.1636 | 0.0327 | True | 4661.9853 | 40 | 11 |
| active_week_share_lifetime | tenure_more | 0.1634 | 0.0371 | False | 1134.9664 | 41 | 28 |
| mean_gap_180d | gap_dynamics | 0.1631 | 0.0408 | False | nan | 42 | <NA> |
| hist_hit_rate_4w | hit_rate_more | 0.1616 | 0.2527 | False | nan | 43 | <NA> |
| active_weeks_4w | weekly_activity | 0.1601 | 0.2527 | False | nan | 44 | <NA> |
| spend_30d | base_spend_basket | 0.1594 | 0.1956 | True | 612.9346 | 45 | 35 |
| elapsed_minus_mean_gap_180d | elapsed_vs_cycle | 0.1553 | 0.0408 | True | 1241.8768 | 46 | 25 |
| decayed_spend_hl30 | decayed_activity | 0.1551 | 0.0013 | False | nan | 47 | <NA> |
| std_trip_hour_90d | shopping_time | 0.1547 | 0.1385 | False | 258.6210 | 48 | 81 |
| hist_hit_rate_52w | hit_rate_more | 0.1522 | 0.0181 | True | 2740.5087 | 49 | 18 |
| personal_return_prob_raw | elapsed_vs_cycle | 0.1497 | 0.1272 | True | 476.8959 | 50 | 45 |
| lifetime_trips_per_week | tenure | 0.1485 | 0.0019 | False | nan | 51 | <NA> |
| store_loyalty_index | base_store | 0.1480 | 0.1017 | False | 161.1315 | 52 | 110 |
| private_label_share_365d | price_promo | 0.1463 | 0.0143 | False | 181.3009 | 53 | 100 |
| shopping_days_14d | window_frequency | 0.1450 | 0.3225 | True | 1638.8435 | 54 | 21 |
| std_basket_items_90d | basket_more | 0.1443 | 0.1430 | False | 39.9168 | 55 | 142 |
| share_gaps_within_h_180d | gap_distribution | 0.1439 | 0.1097 | True | 6828.8027 | 56 | 7 |
| avg_items_per_basket_30d | basket_more | 0.1437 | 0.1956 | False | 102.5566 | 57 | 128 |
| median_gap_90d | gap_distribution | 0.1435 | 0.0908 | True | 3369.2602 | 58 | 15 |
| last_basket_vs_avg_spend | basket_more | 0.1429 | 0.0165 | True | 528.6858 | 59 | 38 |
| shopping_days_365d | window_frequency | 0.1420 | 0.0229 | False | nan | 60 | <NA> |
| discount_share_365d | price_promo | 0.1418 | 0.0056 | False | 179.2033 | 61 | 102 |
| baskets_count_14d | base_frequency | 0.1411 | 0.3225 | False | nan | 62 | <NA> |
| spend_per_item_90d | basket_structure | 0.1404 | 0.0837 | False | 344.7020 | 63 | 58 |
| baskets_count_365d | window_frequency | 0.1400 | 0.0215 | False | 194.2018 | 64 | 96 |
| max_gap_365d | gap_distribution | 0.1399 | 0.0217 | False | 314.8724 | 65 | 66 |
| n_observed_gaps | personal_survival | 0.1394 | 0.0226 | False | nan | 66 | <NA> |
| mean_trips_per_active_week_26w | weekly_activity | 0.1394 | 0.1424 | True | 724.5648 | 67 | 32 |
| discount_share_30d | price_promo | 0.1392 | 0.2224 | False | 1000.7856 | 68 | 29 |
| std_trip_hour_365d | time_more | 0.1390 | 0.0203 | False | 270.0779 | 69 | 78 |
| aov_365d | basket_more | 0.1385 | 0.0041 | False | 174.2768 | 70 | 104 |
| aov_ratio_30_vs_365 | window_ratios | 0.1383 | 0.1915 | True | 524.0359 | 71 | 39 |
| avg_distinct_items_90d | basket_structure | 0.1380 | 0.0837 | False | 339.9661 | 72 | 59 |
| avg_departments_per_basket_90d | category_breadth | 0.1375 | 0.0837 | False | 285.1466 | 73 | 71 |
| perishable_spend_ratio_30d | price_promo | 0.1371 | 0.2533 | False | 202.3648 | 74 | 93 |
| avg_items_per_basket_90d | base_spend_basket | 0.1367 | 0.0837 | False | 70.3603 | 75 | 134 |
| perishable_basket_ratio_90d | base_spend_basket | 0.1366 | 0.1663 | False | 303.5038 | 76 | 68 |
| trips_ratio_7_vs_30 | window_ratios | 0.1355 | 0.4731 | False | 195.3151 | 77 | 95 |
| longest_inactive_week_streak_26w | weekly_activity | 0.1349 | 0.1423 | False | 93.7030 | 78 | 132 |
| expected_days_to_next_trip | elapsed_vs_cycle | 0.1345 | 0.1272 | True | 8261.7907 | 79 | 5 |
| std_basket_spend_90d | basket_structure | 0.1341 | 0.1389 | False | 125.7585 | 80 | 119 |
| n_categories_30d | category_activity | 0.1337 | 0.2755 | False | 1855.5389 | 81 | 20 |
| spend_ratio_90_vs_365 | window_ratios | 0.1333 | 0.0837 | False | 197.9207 | 82 | 94 |
| dept_breadth_30d | dept_breadth_more | 0.1325 | 0.1956 | False | 7.4239 | 83 | 149 |
| perishable_spend_ratio_90d | basket_mix | 0.1322 | 0.1179 | False | 135.4216 | 84 | 113 |
| spend_share_90d_grocery_dry | category_spend_share | 0.1320 | 0.1105 | False | 175.4771 | 85 | 103 |
| private_label_share_90d | basket_mix | 0.1320 | 0.1163 | False | 382.3243 | 86 | 54 |
| avg_basket_spend_30d | basket_structure | 0.1319 | 0.1956 | False | 118.0421 | 87 | 121 |
| spend_trend_30_vs_90 | spend_trend | 0.1317 | 0.1956 | False | 328.5701 | 88 | 62 |
| discount_share_90d | spend_trend | 0.1316 | 0.0969 | False | 106.0959 | 89 | 124 |
| avg_items_per_basket_365d | basket_more | 0.1315 | 0.0053 | False | 131.3111 | 90 | 115 |
| aov_90d | base_spend_basket | 0.1313 | 0.0837 | False | 62.0579 | 91 | 137 |
| active_weeks_52w | weekly_activity | 0.1309 | 0.0300 | False | nan | 92 | <NA> |
| avg_trip_hour_90d | shopping_time | 0.1308 | 0.0837 | False | 164.1701 | 93 | 109 |
| elapsed_vs_median_gap_90d | elapsed_vs_cycle | 0.1299 | 0.1504 | True | 3594.9970 | 94 | 13 |
| spend_ratio_30_vs_180 | multi_window_trends | 0.1295 | 0.1956 | True | 410.5540 | 95 | 49 |
| category_days_30d_dairy_eggs | category_activity | 0.1285 | 0.3503 | True | 777.7093 | 96 | 31 |
| dept_breadth_90d | category_breadth | 0.1281 | 0.1104 | False | 68.6612 | 97 | 136 |
| gap_p90_life | gap_distribution | 0.1281 | 0.0331 | True | 685.5438 | 98 | 33 |
| spend_share_90d_dairy_eggs | category_spend_share | 0.1281 | 0.1861 | False | 170.3086 | 99 | 107 |
| share_gaps_within_h_life | gap_distribution | 0.1281 | 0.0619 | True | 493.4631 | 100 | 42 |
| spend_share_90d_bakery_deli | category_spend_share | 0.1258 | 0.1887 | False | 72.4200 | 101 | 133 |
| lifetime_spend_per_week | tenure_more | 0.1251 | 0.0013 | False | 241.8199 | 102 | 88 |
| urgency_ratio | base_recency_cycle | 0.1248 | 0.1505 | True | 3048.2021 | 103 | 16 |
| evening_trip_share_90d | shopping_time | 0.1247 | 0.1677 | False | 191.7764 | 104 | 98 |
| spend_share_90d_drug_gm | category_spend_share | 0.1239 | 0.1751 | False | 96.4340 | 105 | 131 |
| gap_iqr_180d | gap_dynamics | 0.1237 | 0.0708 | True | 1492.9855 | 106 | 22 |
| spend_14d | multi_window_trends | 0.1236 | 0.3225 | False | 252.2933 | 107 | 85 |
| top_dow_share_180d | weekday_pattern | 0.1235 | 0.0766 | False | 107.2690 | 108 | 123 |
| morning_trip_share_90d | shopping_time | 0.1235 | 0.2821 | False | 103.8010 | 109 | 125 |
| spend_share_90d_meat_seafood | category_spend_share | 0.1221 | 0.2229 | False | 248.2357 | 110 | 86 |
| category_days_30d_bakery_deli | category_activity | 0.1220 | 0.3664 | False | 379.7206 | 111 | 55 |
| current_active_week_streak | weekly_activity | 0.1213 | 0.4731 | False | 120.3198 | 112 | 120 |
| spend_share_90d_frozen | category_spend_share | 0.1211 | 0.2459 | False | 252.8128 | 113 | 83 |
| elapsed_vs_p90_gap_life | elapsed_vs_cycle | 0.1207 | 0.1504 | False | nan | 114 | <NA> |
| gap_p75_life | gap_distribution | 0.1207 | 0.0604 | False | nan | 115 | <NA> |
| small_basket_ratio_90d | basket_structure | 0.1207 | 0.2668 | False | 96.6713 | 116 | 130 |
| category_days_30d_drug_gm | category_activity | 0.1207 | 0.3582 | False | 69.2681 | 117 | 135 |
| days_since_last_grocery_dry | category_recency | 0.1200 | 0.1191 | False | 202.9955 | 118 | 92 |
| days_since_last_basket | base_recency_cycle | 0.1199 | 0.1505 | True | 3563.6214 | 119 | 14 |
| days_since_last_perishable | base_recency_cycle | 0.1172 | 0.1106 | False | 3020.0440 | 120 | 17 |
| spend_share_90d_produce | category_spend_share | 0.1169 | 0.2314 | True | 506.9644 | 121 | 41 |
| elapsed_vs_max_gap_180d | gap_dynamics | 0.1165 | 0.1504 | True | 667.7395 | 122 | 34 |
| n_categories_90d | category_activity | 0.1159 | 0.4021 | False | 298.7557 | 123 | 69 |
| primary_store_trip_share_90d | store_network | 0.1139 | 0.3165 | False | 103.1147 | 124 | 126 |
| days_since_last_dairy_eggs | category_recency | 0.1103 | 0.0726 | True | 2666.3537 | 125 | 19 |
| category_days_30d_meat_seafood | category_activity | 0.1099 | 0.4024 | False | 59.7271 | 126 | 138 |
| category_days_30d_produce | category_activity | 0.1080 | 0.4118 | False | 339.5330 | 127 | 60 |
| avg_trip_hour_365d | time_more | 0.1076 | 0.0136 | False | 280.3094 | 128 | 74 |
| median_inter_trip | base_recency_cycle | 0.1057 | 0.1041 | False | nan | 129 | <NA> |
| shopping_days_7d | window_frequency | 0.1056 | 0.4731 | False | nan | 130 | <NA> |
| baskets_count_7d | multi_window_trends | 0.1054 | 0.4731 | False | 323.1374 | 131 | 64 |
| category_days_30d_frozen | category_activity | 0.1038 | 0.4380 | False | 268.9910 | 132 | 80 |
| days_since_last_drug_gm | category_recency | 0.1033 | 0.0739 | False | 255.9490 | 133 | 82 |
| days_since_last_primary_store_trip | store_network | 0.1033 | 0.1103 | False | 126.2703 | 134 | 118 |
| n_stores_30d | store_more | 0.1023 | 0.4340 | False | 102.8086 | 135 | 127 |
| days_since_last_bakery_deli | category_recency | 0.1019 | 0.0681 | False | 228.9220 | 136 | 89 |
| large_basket_ratio_90d | basket_more | 0.1014 | 0.3990 | False | 43.9812 | 137 | 140 |
| spend_ratio_7_vs_30 | window_ratios | 0.1008 | 0.4731 | True | 601.2878 | 138 | 36 |
| median_gap_365d | gap_distribution | 0.0976 | 0.1035 | False | 383.5724 | 139 | 52 |
| days_since_last_produce | category_recency | 0.0969 | 0.0606 | True | 596.1532 | 140 | 37 |
| median_basket_spend_180d | basket_structure | 0.0964 | 0.0349 | False | 244.2495 | 141 | 87 |
| days_since_last_meat_seafood | category_recency | 0.0943 | 0.0654 | False | 328.0701 | 142 | 63 |
| days_since_last_frozen | category_recency | 0.0937 | 0.0746 | False | 296.6476 | 143 | 70 |
| elapsed_gap_percentile_life | elapsed_vs_cycle | 0.0922 | 0.1872 | False | nan | 144 | <NA> |
| hist_hit_rate_trend_8w_vs_52w | hit_rate_more | 0.0921 | 0.0229 | True | 485.8601 | 145 | 44 |
| gap_trend_last3_vs_median | gap_dynamics | 0.0889 | 0.0820 | False | 280.1879 | 146 | 75 |
| dept_breadth_365d | dept_breadth_more | 0.0884 | 0.1177 | False | 39.4663 | 147 | 143 |
| spend_7d | multi_window_trends | 0.0882 | 0.4731 | False | 357.1158 | 148 | 56 |
| primary_store_trip_share_365d | store_more | 0.0867 | 0.1826 | False | 305.5184 | 149 | 67 |
| last_basket_spend | basket_more | 0.0851 | 0.0059 | False | 314.9648 | 150 | 65 |
| coupon_basket_ratio_365d | price_promo | 0.0801 | 0.4453 | False | 172.8738 | 151 | 105 |
| n_stores_90d | store_network | 0.0733 | 0.3165 | False | 30.0481 | 152 | 144 |
| last_gap | activity_consistency | 0.0723 | 0.1246 | False | 333.8689 | 153 | 61 |
| weekly_spend_slope_12w | trend_slopes | 0.0700 | 0.0890 | False | 180.3705 | 154 | 101 |
| coupon_basket_ratio_90d | coupon_campaign | 0.0699 | 0.6620 | False | 160.2354 | 155 | 111 |
| weekly_trips_slope_12w | trend_slopes | 0.0673 | 0.0966 | True | 463.5326 | 156 | 47 |
| weekly_trips_slope_26w | trend_slopes | 0.0643 | 0.0352 | False | 277.0907 | 157 | 77 |
| second_last_gap | gap_dynamics | 0.0627 | 0.1270 | False | 279.5124 | 158 | 76 |
| coupon_discount_share_90d | basket_structure | 0.0575 | 0.6620 | False | nan | 159 | <NA> |
| classification_3 | demographics | 0.0548 | 0.6796 | True | 4977.7113 | 160 | 10 |
| classification_1 | demographics | 0.0547 | 0.6796 | True | 1289.8296 | 161 | 23 |
| classification_4 | demographics | 0.0547 | 0.6796 | True | 508.8667 | 162 | 40 |
| KID_CATEGORY_DESC | demographics | 0.0546 | 0.6796 | True | 1136.2332 | 163 | 27 |
| classification_5 | demographics | 0.0545 | 0.6796 | False | 164.8623 | 164 | 108 |
| HOMEOWNER_DESC | demographics | 0.0545 | 0.6796 | False | 48.5009 | 165 | 139 |
| new_store_trip_share_90d | store_more | 0.0545 | 0.6124 | False | 194.1454 | 166 | 97 |
| classification_2 | demographics | 0.0545 | 0.6796 | False | 127.6476 | 167 | 117 |
| gas_only_trip_ratio_90d | gas_trips | 0.0517 | 0.7340 | False | 40.9836 | 168 | 141 |
| days_since_last_gas_trip | price_promo | 0.0497 | 0.6006 | False | 97.2257 | 169 | 129 |
| min_gap_90d | gap_dynamics | 0.0494 | 0.5008 | False | 396.7309 | 170 | 51 |
| days_since_last_gas | category_recency | 0.0483 | 0.5971 | False | nan | 171 | <NA> |
| n_stores_180d | store_network | 0.0480 | 0.2416 | False | 20.0677 | 172 | 146 |
| spend_share_90d_gas | category_spend_share | 0.0465 | 0.7307 | False | nan | 173 | <NA> |
| gas_only_trips_90d | price_promo | 0.0430 | 0.7340 | False | nan | 174 | <NA> |
| days_since_last_other_store_trip | store_more | 0.0420 | 0.1800 | False | 171.1909 | 175 | 106 |
| days_since_last_campaign_start | campaign_history | 0.0317 | 0.7310 | False | 182.4006 | 176 | 99 |
| campaign_days_covered_90d | campaign_more | 0.0282 | 0.7482 | False | nan | 177 | <NA> |
| n_long_gaps_365d | gap_distribution | 0.0271 | 0.1633 | False | 269.6096 | 178 | 79 |
| campaigns_received_180d | coupon_campaign | 0.0264 | 0.7366 | False | nan | 179 | <NA> |
| campaigns_received_total | campaign_history | 0.0238 | 0.7310 | False | 0.0000 | 180 | 152 |
| is_targeted_by_active_campaign | base_marketing | 0.0219 | 0.8436 | False | nan | 181 | <NA> |
| active_campaign_count | coupon_campaign | 0.0208 | 0.8436 | False | 0.0000 | 182 | 152 |
| days_since_last_campaign_end | campaign_history | 0.0207 | 0.8091 | False | 115.1621 | 183 | 122 |
| type_a_campaigns_received_total | campaign_history | 0.0201 | 0.7645 | False | 22.5198 | 184 | 145 |
| new_depts_90d | dept_breadth_more | 0.0193 | 0.4378 | False | 133.2140 | 185 | 114 |
| days_until_active_campaign_end | coupon_campaign | 0.0183 | 0.8436 | False | nan | 186 | <NA> |
| days_since_last_coupon_redemption | coupon_campaign | 0.0180 | 0.9658 | False | nan | 187 | <NA> |
| last_basket_items | basket_more | 0.0156 | 0.0869 | False | 282.7933 | 188 | 73 |
| type_b_campaigns_received_total | campaign_more | 0.0124 | 0.8903 | False | 3.4998 | 189 | 151 |
| active_type_a | campaign_more | 0.0111 | 0.8879 | False | 4.0990 | 190 | 150 |
| primary_store_display_items | causal_store | 0.0096 | 0.0531 | False | 383.4721 | 191 | 53 |
| redemptions_365d | price_promo | 0.0091 | 0.9658 | False | 0.0000 | 192 | 152 |
| coupon_redemption_count_180d | base_marketing | 0.0081 | 0.9672 | False | nan | 193 | <NA> |
| primary_store_mailer_items | causal_store | 0.0078 | 0.0301 | True | 1214.9447 | 194 | 26 |
| coupons_redeemed_lifetime | campaign_history | 0.0062 | 0.9658 | False | nan | 195 | <NA> |
| active_type_b | campaign_more | 0.0055 | 0.9455 | False | 7.5708 | 196 | 148 |
| type_c_campaigns_received_total | campaign_more | 0.0036 | 0.9851 | False | 0.0000 | 197 | 152 |
| days_since_first_purchase | tenure | 0.0018 | 0.0038 | False | 397.8372 | 198 | 50 |
| active_type_c | campaign_more | 0.0005 | 0.9951 | False | nan | 199 | <NA> |
| holiday_days_in_window | calendar | 0.0000 | 0.8837 | False | 12.4993 | 200 | 147 |
