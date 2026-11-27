# Feature-Group Ablation Report

Core model: the 27 production features. Each row adds one EDA-driven feature group
(`FEATURE_GROUPS` in `src/features/feature_builder.py`). LightGBM metrics are the
mean over 3 seeds. **Decisions use the validation cutoffs
([501, 508, 515, 522, 529, 536, 543, 550, 557, 564, 571, 578, 585, 592]); test cutoffs ([599, 606, 613, 620, 627, 634, 641, 648, 655, 662, 669, 676, 683, 690, 697, 704]) are shown for transparency only.**

| Config | # Features | LGB Val ROC-AUC | Δ Val | LGB Val BSS | LGB Test ROC-AUC | Δ Test | LGB Test BSS | LR Val ROC-AUC | LR Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| core (27) | 27 | 0.8405 ± 0.0001 | +0.0000 | 0.347 | 0.8339 | +0.0000 | 0.333 | 0.8355 | 0.8287 |
| core + category_breadth | 29 | 0.8406 ± 0.0000 | +0.0001 | 0.347 | 0.8341 | +0.0002 | 0.333 | 0.8354 | 0.8288 |
| core + gas_trips | 29 | 0.8405 ± 0.0000 | -0.0000 | 0.347 | 0.8340 | +0.0001 | 0.333 | 0.8355 | 0.8288 |
| core + regularity | 28 | 0.8407 ± 0.0000 | +0.0002 | 0.347 | 0.8341 | +0.0002 | 0.333 | 0.8355 | 0.8287 |
| core + basket_mix | 29 | 0.8405 ± 0.0000 | -0.0000 | 0.347 | 0.8340 | +0.0001 | 0.333 | 0.8355 | 0.8288 |
| core + coupon_campaign | 32 | 0.8404 ± 0.0000 | -0.0001 | 0.347 | 0.8337 | -0.0002 | 0.333 | 0.8353 | 0.8287 |
| core + causal_store | 29 | 0.8404 ± 0.0001 | -0.0001 | 0.347 | 0.8340 | +0.0001 | 0.333 | 0.8354 | 0.8288 |
| core + personal_survival | 29 | 0.8408 ± 0.0000 | +0.0003 | 0.347 | 0.8341 | +0.0002 | 0.333 | 0.8371 | 0.8307 |
| core + hit_rate_history | 29 | 0.8410 ± 0.0000 | +0.0005 | 0.348 | 0.8343 | +0.0004 | 0.334 | 0.8375 | 0.8314 |
| core + activity_consistency | 31 | 0.8411 ± 0.0000 | +0.0005 | 0.348 | 0.8349 | +0.0010 | 0.335 | 0.8372 | 0.8316 |
| core + tenure | 29 | 0.8405 ± 0.0000 | -0.0001 | 0.347 | 0.8337 | -0.0001 | 0.333 | 0.8355 | 0.8286 |
| core + spend_trend | 29 | 0.8406 ± 0.0000 | +0.0001 | 0.347 | 0.8339 | +0.0000 | 0.333 | 0.8354 | 0.8287 |
| core + calendar | 28 | 0.8405 ± 0.0000 | +0.0000 | 0.347 | 0.8339 | +0.0000 | 0.333 | 0.8355 | 0.8287 |
| core + category_recency | 35 | 0.8408 ± 0.0001 | +0.0003 | 0.347 | 0.8340 | +0.0001 | 0.333 | 0.8357 | 0.8289 |
| core + category_spend_share | 35 | 0.8406 ± 0.0000 | +0.0001 | 0.347 | 0.8338 | -0.0001 | 0.333 | 0.8357 | 0.8288 |
| core + gap_dynamics | 33 | 0.8413 ± 0.0000 | +0.0008 | 0.348 | 0.8346 | +0.0007 | 0.334 | 0.8362 | 0.8292 |
| core + multi_window_trends | 34 | 0.8405 ± 0.0001 | -0.0001 | 0.347 | 0.8342 | +0.0003 | 0.334 | 0.8358 | 0.8292 |
| core + basket_structure | 35 | 0.8407 ± 0.0000 | +0.0002 | 0.347 | 0.8340 | +0.0001 | 0.333 | 0.8356 | 0.8287 |
| core + shopping_time | 31 | 0.8405 ± 0.0001 | -0.0000 | 0.347 | 0.8339 | +0.0000 | 0.333 | 0.8354 | 0.8287 |
| core + store_network | 31 | 0.8405 ± 0.0000 | +0.0000 | 0.347 | 0.8339 | -0.0000 | 0.333 | 0.8355 | 0.8287 |
| core + campaign_history | 32 | 0.8403 ± 0.0001 | -0.0002 | 0.346 | 0.8338 | -0.0001 | 0.333 | 0.8353 | 0.8286 |
| core + window_frequency | 37 | 0.8411 ± 0.0000 | +0.0006 | 0.348 | 0.8349 | +0.0010 | 0.335 | 0.8370 | 0.8313 |
| core + weekly_activity | 34 | 0.8411 ± 0.0001 | +0.0006 | 0.348 | 0.8345 | +0.0006 | 0.334 | 0.8378 | 0.8316 |
| core + hit_rate_more | 31 | 0.8409 ± 0.0000 | +0.0004 | 0.348 | 0.8346 | +0.0007 | 0.334 | 0.8374 | 0.8318 |
| core + decayed_activity | 31 | 0.8403 ± 0.0000 | -0.0002 | 0.346 | 0.8338 | -0.0001 | 0.333 | 0.8359 | 0.8291 |
| core + trend_slopes | 30 | 0.8404 ± 0.0001 | -0.0001 | 0.347 | 0.8339 | +0.0000 | 0.333 | 0.8355 | 0.8286 |
| core + window_ratios | 33 | 0.8406 ± 0.0000 | +0.0001 | 0.347 | 0.8343 | +0.0004 | 0.334 | 0.8355 | 0.8291 |
| core + gap_distribution | 37 | 0.8415 ± 0.0000 | +0.0010 | 0.349 | 0.8349 | +0.0010 | 0.335 | 0.8369 | 0.8297 |
| core + elapsed_vs_cycle | 33 | 0.8414 ± 0.0001 | +0.0008 | 0.349 | 0.8344 | +0.0005 | 0.334 | 0.8374 | 0.8309 |
| core + weekday_pattern | 29 | 0.8405 ± 0.0001 | +0.0000 | 0.347 | 0.8339 | +0.0000 | 0.333 | 0.8356 | 0.8289 |
| core + basket_more | 35 | 0.8407 ± 0.0001 | +0.0002 | 0.347 | 0.8340 | +0.0001 | 0.333 | 0.8354 | 0.8288 |
| core + category_activity | 36 | 0.8406 ± 0.0000 | +0.0001 | 0.347 | 0.8343 | +0.0004 | 0.334 | 0.8357 | 0.8294 |
| core + dept_breadth_more | 30 | 0.8404 ± 0.0001 | -0.0001 | 0.347 | 0.8339 | -0.0000 | 0.333 | 0.8355 | 0.8288 |
| core + price_promo | 35 | 0.8405 ± 0.0001 | +0.0000 | 0.347 | 0.8339 | +0.0000 | 0.333 | 0.8352 | 0.8288 |
| core + campaign_more | 33 | 0.8404 ± 0.0000 | -0.0001 | 0.347 | 0.8338 | -0.0001 | 0.333 | 0.8353 | 0.8287 |
| core + store_more | 31 | 0.8405 ± 0.0001 | +0.0000 | 0.347 | 0.8339 | -0.0000 | 0.333 | 0.8354 | 0.8287 |
| core + time_more | 29 | 0.8405 ± 0.0000 | -0.0000 | 0.347 | 0.8339 | -0.0000 | 0.333 | 0.8355 | 0.8287 |
| core + tenure_more | 31 | 0.8405 ± 0.0000 | -0.0001 | 0.347 | 0.8341 | +0.0002 | 0.333 | 0.8362 | 0.8300 |
| core + all groups (200) | 200 | 0.8424 ± 0.0001 | +0.0019 | 0.351 | 0.8360 | +0.0021 | 0.337 | 0.8395 | 0.8329 |

**Seed noise (std of LGB Val ROC-AUC on the core set): 0.0001.**
Best validation config: `core + all groups (200)` (+0.0019 vs core).

## Spearman correlation of each new feature with `baskets_count_60d` (train set)

High correlation means the signal is largely already captured by the core frequency features.

| Feature | ρ with baskets_count_60d |
| :--- | :---: |
| `shopping_days_60d` | 0.993 |
| `decayed_trips_hl30` | 0.983 |
| `shopping_days_90d` | 0.968 |
| `decayed_trips_hl14` | 0.968 |
| `hist_hit_rate_8w` | 0.955 |
| `active_weeks_8w` | 0.955 |
| `baskets_count_120d` | 0.948 |
| `active_weeks_12w` | 0.947 |
| `hist_hit_rate_12w` | 0.947 |
| `non_gas_baskets_count_30d` | 0.928 |
| `shopping_days_28d` | 0.926 |
| `decayed_trips_hl7` | 0.913 |
| `shopping_days_180d` | 0.908 |
| `mean_gap_90d` | -0.905 |
| `hist_hit_rate_24w` | 0.895 |
| `category_days_30d_grocery_dry` | 0.891 |
| `active_weeks_26w` | 0.885 |
| `median_gap_90d` | -0.882 |
| `hist_hit_rate_4w` | 0.881 |
| `active_weeks_4w` | 0.881 |
| `max_gap_90d` | -0.872 |
| `spend_60d` | 0.872 |
| `active_week_share_lifetime` | 0.860 |
| `lifetime_trips_per_week` | 0.859 |
| `decayed_spend_hl30` | 0.858 |
| `personal_return_prob` | 0.850 |
| `mean_gap_180d` | -0.837 |
| `shopping_days_14d` | 0.835 |
| `spend_120d` | 0.832 |
| `hist_hit_rate_52w` | 0.823 |
| `baskets_count_365d` | 0.822 |
| `shopping_days_365d` | 0.821 |
| `share_gaps_within_h_180d` | 0.812 |
| `n_observed_gaps` | 0.807 |
| `dept_breadth_30d` | 0.793 |
| `n_categories_30d` | 0.792 |
| `dept_breadth_90d` | 0.786 |
| `expected_days_to_next_trip` | -0.784 |
| `category_days_30d_dairy_eggs` | 0.782 |
| `longest_inactive_week_streak_26w` | -0.780 |
| `std_gap_90d` | -0.780 |
| `mean_trips_per_active_week_26w` | 0.778 |
| `category_days_30d_drug_gm` | 0.776 |
| `max_gap_365d` | -0.773 |
| `category_days_30d_bakery_deli` | 0.762 |
| `dow_entropy_180d` | 0.760 |
| `min_gap_90d` | -0.760 |
| `active_weeks_52w` | 0.758 |
| `lifetime_spend_per_week` | 0.758 |
| `personal_return_prob_raw` | 0.755 |
| `current_active_week_streak` | 0.755 |
| `spend_14d` | 0.753 |
| `gap_p75_life` | -0.748 |
| `gap_p90_life` | -0.746 |
| `n_categories_90d` | 0.742 |
| `days_since_last_grocery_dry` | -0.737 |
| `spend_365d` | 0.734 |
| `share_gaps_within_h_life` | 0.730 |
| `baskets_count_7d` | 0.724 |
| `category_days_30d_meat_seafood` | 0.724 |
| `lifetime_spend` | 0.723 |
| `shopping_days_7d` | 0.719 |
| `days_since_last_primary_store_trip` | -0.711 |
| `category_days_30d_produce` | 0.705 |
| `days_since_last_drug_gm` | -0.705 |
| `days_since_last_dairy_eggs` | -0.705 |
| `category_days_30d_frozen` | 0.702 |
| `n_stores_30d` | 0.700 |
| `days_since_last_bakery_deli` | -0.697 |
| `days_since_last_frozen` | -0.675 |
| `days_since_last_meat_seafood` | -0.673 |
| `spend_7d` | 0.668 |
| `days_since_last_produce` | -0.666 |
| `dept_breadth_365d` | 0.644 |
| `last_gap` | -0.643 |
| `top_dow_share_180d` | -0.642 |
| `avg_items_per_basket_30d` | 0.610 |
| `second_last_gap` | -0.602 |
| `gap_iqr_180d` | -0.601 |
| `std_basket_items_90d` | 0.600 |
| `hist_hit_rate_trend_8w_vs_52w` | 0.599 |
| `n_stores_90d` | 0.584 |
| `max_basket_spend_90d` | 0.563 |
| `trips_ratio_30_vs_365` | 0.514 |
| `spend_ratio_7_vs_30` | 0.492 |
| `trips_ratio_60_vs_180` | 0.492 |
| `days_since_last_other_store_trip` | -0.490 |
| `gas_only_trips_90d` | 0.478 |
| `n_stores_180d` | 0.471 |
| `spend_ratio_30_vs_180` | 0.468 |
| `aov_ratio_30_vs_365` | 0.467 |
| `trips_ratio_7_vs_30` | 0.467 |
| `spend_ratio_90_vs_365` | 0.464 |
| `std_basket_spend_90d` | 0.462 |
| `discount_share_30d` | 0.457 |
| `avg_basket_spend_30d` | 0.455 |
| `elapsed_vs_max_gap_180d` | -0.454 |
| `elapsed_vs_p90_gap_life` | -0.438 |
| `days_since_last_gas` | -0.431 |
| `days_since_last_gas_trip` | -0.431 |
| `spend_share_90d_gas` | 0.424 |
| `coupon_discount_share_90d` | 0.420 |
| `trips_ratio_14_vs_90` | 0.419 |
| `gas_only_trip_ratio_90d` | 0.418 |
| `days_ratio_14_vs_90` | 0.412 |
| `perishable_spend_ratio_30d` | 0.404 |
| `elapsed_gap_percentile_life` | -0.398 |
| `coupon_basket_ratio_90d` | 0.388 |
| `spend_trend_30_vs_90` | 0.376 |
| `weekly_trips_slope_26w` | 0.374 |
| `private_label_share_90d` | 0.374 |
| `campaigns_received_180d` | 0.343 |
| `campaign_days_covered_90d` | 0.343 |
| `new_depts_90d` | 0.340 |
| `spend_share_90d_drug_gm` | 0.340 |
| `spend_share_90d_produce` | 0.335 |
| `spend_share_90d_frozen` | 0.335 |
| `campaigns_received_total` | 0.335 |
| `n_long_gaps_365d` | -0.334 |
| `avg_items_per_basket_365d` | 0.319 |
| `spend_share_90d_bakery_deli` | 0.310 |
| `spend_share_90d_meat_seafood` | 0.310 |
| `spend_share_90d_dairy_eggs` | 0.309 |
| `type_a_campaigns_received_total` | 0.299 |
| `small_basket_ratio_90d` | 0.295 |
| `active_campaign_count` | 0.288 |
| `coupon_basket_ratio_365d` | 0.287 |
| `days_until_active_campaign_end` | 0.287 |
| `large_basket_ratio_90d` | 0.286 |
| `gap_trend_last3_vs_median` | -0.276 |
| `avg_distinct_items_90d` | 0.258 |
| `discount_share_90d` | 0.253 |
| `type_b_campaigns_received_total` | 0.247 |
| `avg_departments_per_basket_90d` | 0.230 |
| `active_type_a` | 0.221 |
| `morning_trip_share_90d` | 0.219 |
| `spend_share_90d_grocery_dry` | 0.219 |
| `gap_skew_life` | 0.216 |
| `days_since_last_campaign_start` | -0.210 |
| `cv_inter_trip` | -0.194 |
| `active_type_b` | 0.187 |
| `std_trip_hour_90d` | 0.183 |
| `elapsed_vs_median_gap_90d` | -0.182 |
| `perishable_spend_ratio_90d` | 0.181 |
| `days_since_last_campaign_end` | -0.178 |
| `days_since_last_coupon_redemption` | -0.169 |
| `redemptions_365d` | 0.169 |
| `coupons_redeemed_lifetime` | 0.169 |
| `private_label_share_365d` | 0.150 |
| `weekly_trips_slope_12w` | 0.142 |
| `new_store_trip_share_90d` | 0.128 |
| `weekly_spend_slope_12w` | 0.112 |
| `type_c_campaigns_received_total` | 0.107 |
| `std_trip_hour_365d` | 0.103 |
| `median_basket_spend_180d` | 0.073 |
| `spend_per_item_90d` | -0.068 |
| `active_type_c` | 0.067 |
| `primary_store_trip_share_90d` | 0.061 |
| `avg_trip_hour_365d` | -0.059 |
| `last_basket_items` | 0.056 |
| `evening_trip_share_90d` | 0.054 |
| `primary_store_trip_share_365d` | -0.053 |
| `avg_trip_hour_90d` | -0.049 |
| `primary_store_mailer_items` | 0.045 |
| `primary_store_display_items` | 0.044 |
| `aov_365d` | 0.025 |
| `last_basket_vs_avg_spend` | -0.019 |
| `days_since_first_purchase` | 0.019 |
| `last_basket_spend` | 0.014 |
| `elapsed_minus_mean_gap_180d` | 0.011 |
| `cutoff_week_of_year` | -0.010 |
| `holiday_days_in_window` | -0.008 |
| `discount_share_365d` | -0.005 |
