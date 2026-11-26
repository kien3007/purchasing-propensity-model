# Statistical screening of the candidate features (train only)

Train cutoffs only (55,000 rows, 104 features). Reported for transparency; the model-based selection is what decides the production set.

- Near-constant (most frequent value > 99%): 0 features.
- Near-duplicate pairs (|Spearman| > 0.95): 17; both members selected in 9, one member in 1, none in 7.
- Agreement between the mutual-information ranking and the LightGBM gain ranking: Spearman 0.57; the top 75 by mutual information share 62/75 features with the selected set.

### Near-duplicate pairs

| feature_a | feature_b | spearman | a_selected | b_selected |
| --- | --- | --- | --- | --- |
| baskets_count_30d | non_gas_baskets_count_30d | 0.989 | True | True |
| baskets_count_30d | shopping_days_28d | 0.983 | True | True |
| baskets_count_60d | baskets_count_90d | 0.973 | True | True |
| baskets_count_90d | active_weeks_12w | 0.962 | True | True |
| baskets_count_180d | lifetime_trips_per_week | 0.952 | True | True |
| baskets_count_180d | mean_gap_180d | -0.955 | True | True |
| spend_90d | spend_60d | 0.970 | True | True |
| is_targeted_by_active_campaign | active_campaign_count | 0.999 | False | False |
| is_targeted_by_active_campaign | days_until_active_campaign_end | 0.996 | False | False |
| coupon_redemption_count_180d | days_since_last_coupon_redemption | -0.979 | False | False |
| coupon_redemption_count_180d | coupons_redeemed_lifetime | 0.977 | False | False |
| gas_only_trip_ratio_90d | spend_share_90d_gas | 0.986 | True | False |
| non_gas_baskets_count_30d | shopping_days_28d | 0.975 | True | True |
| coupon_basket_ratio_90d | coupon_discount_share_90d | 0.983 | True | True |
| days_since_last_coupon_redemption | coupons_redeemed_lifetime | -1.000 | False | False |
| campaigns_received_180d | campaigns_received_total | 0.987 | False | False |
| active_campaign_count | days_until_active_campaign_end | 0.995 | False | False |

### Ranking by mutual information (all features)


| feature | group | mutual_info | top_value_share | selected | gain | mi_rank | gain_rank |
| --- | --- | --- | --- | --- | --- | --- | --- |
| std_inter_trip | core | 0.2104 | 0.0371 | True | 851.9531 | 1 | 27 |
| trips_ratio_60_vs_180 | multi_window_trends | 0.1993 | 0.1184 | True | 373.4611 | 2 | 41 |
| active_weeks_12w | activity_consistency | 0.1950 | 0.1204 | True | 111289.0117 | 3 | 1 |
| frequency_momentum_30_vs_90 | core | 0.1944 | 0.1958 | True | 519.3272 | 4 | 33 |
| baskets_count_60d | core | 0.1917 | 0.1184 | True | 34640.3984 | 5 | 2 |
| personal_return_prob_14d | personal_survival | 0.1910 | 0.0061 | True | 27363.7599 | 6 | 3 |
| max_basket_spend_90d | basket_structure | 0.1907 | 0.0835 | False | 86.3402 | 7 | 84 |
| baskets_count_90d | core | 0.1896 | 0.0835 | True | 12346.7861 | 8 | 7 |
| hist_14d_hit_rate_8w | hit_rate_history | 0.1886 | 0.3813 | True | 12808.4006 | 9 | 5 |
| spend_90d | core | 0.1827 | 0.0835 | True | 315.3408 | 10 | 47 |
| baskets_count_30d | core | 0.1811 | 0.1958 | True | 2999.4914 | 11 | 13 |
| spend_60d | multi_window_trends | 0.1807 | 0.1184 | True | 1120.3846 | 12 | 23 |
| shopping_days_28d | activity_consistency | 0.1798 | 0.2059 | True | 25412.1293 | 13 | 4 |
| baskets_count_180d | core | 0.1783 | 0.0347 | True | 2115.3834 | 14 | 17 |
| cv_inter_trip | regularity | 0.1777 | 0.0362 | True | 470.6376 | 15 | 36 |
| hist_14d_hit_rate_24w | hit_rate_history | 0.1775 | 0.2026 | True | 6295.5202 | 16 | 8 |
| non_gas_baskets_count_30d | gas_trips | 0.1771 | 0.2003 | True | 3660.2994 | 17 | 11 |
| spend_180d | core | 0.1760 | 0.0347 | True | 247.8947 | 18 | 54 |
| trips_ratio_14_vs_90 | multi_window_trends | 0.1738 | 0.3222 | True | 441.6822 | 19 | 38 |
| max_gap_90d | activity_consistency | 0.1733 | 0.0331 | True | 5974.3137 | 20 | 9 |
| mean_gap_180d | gap_dynamics | 0.1676 | 0.0408 | True | 4413.5972 | 21 | 10 |
| spend_30d | core | 0.1629 | 0.1958 | True | 598.1932 | 22 | 30 |
| std_trip_hour_90d | shopping_time | 0.1608 | 0.1384 | True | 1057.5512 | 23 | 24 |
| store_loyalty_index | core | 0.1571 | 0.1019 | True | 216.2333 | 24 | 59 |
| lifetime_trips_per_week | tenure | 0.1535 | 0.0021 | True | 930.0826 | 25 | 25 |
| avg_departments_per_basket_90d | category_breadth | 0.1508 | 0.0835 | True | 189.1949 | 26 | 64 |
| baskets_count_14d | core | 0.1466 | 0.3222 | True | 906.5281 | 27 | 26 |
| avg_trip_hour_90d | shopping_time | 0.1462 | 0.0835 | True | 178.8367 | 28 | 65 |
| n_observed_gaps | personal_survival | 0.1458 | 0.0229 | True | 1176.1483 | 29 | 22 |
| days_since_last_basket | core | 0.1454 | 0.1510 | True | 12424.9071 | 30 | 6 |
| avg_items_per_basket_90d | core | 0.1451 | 0.0835 | False | 120.9379 | 31 | 78 |
| avg_distinct_items_90d | basket_structure | 0.1448 | 0.0835 | True | 309.5999 | 32 | 48 |
| perishable_basket_ratio_90d | core | 0.1444 | 0.1663 | True | 269.4694 | 33 | 51 |
| dept_breadth_90d | category_breadth | 0.1438 | 0.1103 | False | 0.0000 | 34 | 100 |
| spend_per_item_90d | basket_structure | 0.1418 | 0.0835 | True | 229.2044 | 35 | 57 |
| days_since_last_grocery_dry | category_recency | 0.1404 | 0.1199 | False | 116.7375 | 36 | 80 |
| urgency_ratio | core | 0.1401 | 0.1510 | True | 2341.2991 | 37 | 15 |
| evening_trip_share_90d | shopping_time | 0.1400 | 0.1679 | False | 119.5349 | 38 | 79 |
| morning_trip_share_90d | shopping_time | 0.1392 | 0.2825 | False | 58.8928 | 39 | 87 |
| days_since_last_perishable | core | 0.1384 | 0.1113 | True | 2234.4971 | 40 | 16 |
| spend_trend_30_vs_90 | spend_trend | 0.1349 | 0.1958 | True | 151.3582 | 41 | 68 |
| perishable_spend_ratio_90d | basket_mix | 0.1333 | 0.1176 | True | 137.6708 | 42 | 74 |
| elapsed_vs_max_gap_180d | gap_dynamics | 0.1321 | 0.1510 | True | 473.4108 | 43 | 35 |
| std_basket_spend_90d | basket_structure | 0.1310 | 0.1389 | True | 1389.8608 | 44 | 20 |
| spend_share_90d_grocery_dry | category_spend_share | 0.1292 | 0.1104 | False | 110.8101 | 45 | 81 |
| discount_share_90d | spend_trend | 0.1284 | 0.0968 | True | 144.7113 | 46 | 72 |
| private_label_share_90d | basket_mix | 0.1274 | 0.1161 | True | 209.7080 | 47 | 60 |
| days_since_last_dairy_eggs | category_recency | 0.1273 | 0.0738 | True | 1769.7215 | 48 | 18 |
| aov_90d | core | 0.1269 | 0.0835 | False | 44.0136 | 49 | 88 |
| spend_14d | multi_window_trends | 0.1267 | 0.3222 | True | 647.2230 | 50 | 28 |
| spend_share_90d_dairy_eggs | category_spend_share | 0.1255 | 0.1861 | False | 134.9926 | 51 | 76 |
| avg_basket_spend_30d | basket_structure | 0.1245 | 0.1958 | True | 371.9730 | 52 | 42 |
| primary_store_trip_share_90d | store_network | 0.1243 | 0.3174 | False | 84.8088 | 53 | 85 |
| spend_share_90d_bakery_deli | category_spend_share | 0.1242 | 0.1884 | True | 205.3037 | 54 | 61 |
| spend_ratio_30_vs_180 | multi_window_trends | 0.1241 | 0.1958 | True | 141.4375 | 55 | 73 |
| small_basket_ratio_90d | basket_structure | 0.1229 | 0.2665 | False | 110.4258 | 56 | 82 |
| days_since_last_primary_store_trip | store_network | 0.1216 | 0.1112 | True | 342.8254 | 57 | 44 |
| days_since_last_bakery_deli | category_recency | 0.1210 | 0.0682 | True | 341.2416 | 58 | 46 |
| gap_iqr_180d | gap_dynamics | 0.1200 | 0.0707 | True | 2445.8940 | 59 | 14 |
| spend_share_90d_drug_gm | category_spend_share | 0.1168 | 0.1753 | True | 163.5343 | 60 | 66 |
| spend_share_90d_meat_seafood | category_spend_share | 0.1166 | 0.2228 | True | 198.7299 | 61 | 63 |
| spend_share_90d_produce | category_spend_share | 0.1151 | 0.2315 | True | 560.2403 | 62 | 31 |
| days_since_last_drug_gm | category_recency | 0.1144 | 0.0733 | True | 360.2466 | 63 | 43 |
| days_since_last_produce | category_recency | 0.1139 | 0.0608 | True | 637.8805 | 64 | 29 |
| spend_share_90d_frozen | category_spend_share | 0.1123 | 0.2457 | True | 298.8859 | 65 | 49 |
| days_since_last_meat_seafood | category_recency | 0.1109 | 0.0656 | False | 127.2571 | 66 | 77 |
| days_since_last_frozen | category_recency | 0.1100 | 0.0749 | True | 198.8075 | 67 | 62 |
| baskets_count_7d | multi_window_trends | 0.1059 | 0.4761 | True | 381.7855 | 68 | 40 |
| median_inter_trip | core | 0.0994 | 0.1043 | True | 535.6856 | 69 | 32 |
| median_basket_spend_180d | basket_structure | 0.0988 | 0.0347 | True | 158.6244 | 70 | 67 |
| spend_7d | multi_window_trends | 0.0965 | 0.4761 | True | 458.9060 | 71 | 37 |
| gap_trend_last3_vs_median | gap_dynamics | 0.0949 | 0.0825 | True | 247.1147 | 72 | 55 |
| n_stores_90d | store_network | 0.0889 | 0.3174 | False | 0.0000 | 73 | 100 |
| last_gap | activity_consistency | 0.0713 | 0.1241 | True | 253.1930 | 74 | 53 |
| coupon_basket_ratio_90d | coupon_campaign | 0.0693 | 0.6614 | True | 146.9888 | 75 | 71 |
| second_last_gap | gap_dynamics | 0.0637 | 0.1270 | True | 240.0080 | 76 | 56 |
| n_stores_180d | store_network | 0.0614 | 0.2417 | False | 11.6460 | 77 | 92 |
| classification_1 | core | 0.0610 | 0.6796 | True | 1744.4676 | 78 | 19 |
| classification_3 | core | 0.0610 | 0.6796 | True | 3537.9769 | 79 | 12 |
| classification_4 | core | 0.0608 | 0.6796 | True | 341.7347 | 80 | 45 |
| classification_5 | core | 0.0607 | 0.6796 | True | 223.1917 | 81 | 58 |
| KID_CATEGORY_DESC | core | 0.0607 | 0.6796 | True | 149.5511 | 82 | 70 |
| HOMEOWNER_DESC | core | 0.0606 | 0.6796 | False | 33.0062 | 83 | 89 |
| classification_2 | core | 0.0605 | 0.6796 | True | 287.1749 | 84 | 50 |
| coupon_discount_share_90d | basket_structure | 0.0588 | 0.6614 | True | 149.6431 | 85 | 69 |
| gas_only_trip_ratio_90d | gas_trips | 0.0489 | 0.7334 | True | 136.6373 | 86 | 75 |
| days_since_last_gas | category_recency | 0.0460 | 0.5972 | False | 70.6233 | 87 | 86 |
| min_gap_90d | gap_dynamics | 0.0442 | 0.5005 | True | 1241.3006 | 88 | 21 |
| spend_share_90d_gas | category_spend_share | 0.0422 | 0.7301 | False | 29.4613 | 89 | 90 |
| days_since_last_campaign_start | campaign_history | 0.0310 | 0.7306 | False | 94.4578 | 90 | 83 |
| campaigns_received_180d | coupon_campaign | 0.0301 | 0.7368 | False | 7.6210 | 91 | 95 |
| campaigns_received_total | campaign_history | 0.0254 | 0.7306 | False | 0.0000 | 92 | 100 |
| type_a_campaigns_received_total | campaign_history | 0.0233 | 0.7657 | False | 9.7321 | 93 | 94 |
| active_campaign_count | coupon_campaign | 0.0226 | 0.8470 | False | 0.0000 | 94 | 100 |
| days_until_active_campaign_end | coupon_campaign | 0.0217 | 0.8470 | False | 11.9459 | 95 | 91 |
| is_targeted_by_active_campaign | core | 0.0213 | 0.8470 | False | 0.0000 | 96 | 100 |
| days_since_last_campaign_end | campaign_history | 0.0157 | 0.8041 | False | 0.0000 | 97 | 100 |
| days_since_last_coupon_redemption | coupon_campaign | 0.0118 | 0.9657 | False | 0.0000 | 98 | 100 |
| primary_store_display_items | causal_store | 0.0100 | 0.0520 | True | 255.6220 | 99 | 52 |
| coupons_redeemed_lifetime | campaign_history | 0.0072 | 0.9657 | False | 0.0000 | 100 | 100 |
| primary_store_mailer_items | causal_store | 0.0069 | 0.0302 | True | 395.0495 | 101 | 39 |
| coupon_redemption_count_180d | core | 0.0037 | 0.9672 | False | 0.0000 | 102 | 100 |
| days_since_first_purchase | tenure | 0.0013 | 0.0041 | True | 499.9877 | 103 | 34 |
| holiday_days_in_window | calendar | 0.0000 | 0.8182 | False | 11.0284 | 104 | 93 |
