# Feature-Group Ablation Report

Core model: the 27 production features. Each row adds one EDA-driven feature group
(`FEATURE_GROUPS` in `src/features/feature_builder.py`). LightGBM metrics are the
mean over 3 seeds. **Decisions use the validation cutoffs
([508, 522, 536, 550, 564, 578, 592]); test cutoffs ([606, 620, 634, 648, 662, 676, 690]) are shown for transparency only.**

| Config | # Features | LGB Val ROC-AUC | Δ Val | LGB Val BSS | LGB Test ROC-AUC | Δ Test | LGB Test BSS | LR Val ROC-AUC | LR Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| core (27) | 27 | 0.8702 ± 0.0001 | +0.0000 | 0.376 | 0.8646 | +0.0000 | 0.365 | 0.8674 | 0.8600 |
| core + category_breadth | 29 | 0.8703 ± 0.0001 | +0.0002 | 0.377 | 0.8645 | -0.0001 | 0.364 | 0.8673 | 0.8601 |
| core + gas_trips | 29 | 0.8702 ± 0.0001 | +0.0000 | 0.376 | 0.8645 | -0.0001 | 0.364 | 0.8673 | 0.8601 |
| core + regularity | 28 | 0.8703 ± 0.0001 | +0.0001 | 0.377 | 0.8645 | -0.0001 | 0.365 | 0.8674 | 0.8602 |
| core + basket_mix | 29 | 0.8703 ± 0.0001 | +0.0001 | 0.377 | 0.8647 | +0.0001 | 0.365 | 0.8675 | 0.8601 |
| core + coupon_campaign | 32 | 0.8703 ± 0.0001 | +0.0001 | 0.377 | 0.8646 | -0.0001 | 0.365 | 0.8673 | 0.8602 |
| core + causal_store | 29 | 0.8702 ± 0.0002 | +0.0001 | 0.377 | 0.8647 | +0.0000 | 0.365 | 0.8672 | 0.8600 |
| core + personal_survival | 29 | 0.8706 ± 0.0000 | +0.0004 | 0.377 | 0.8648 | +0.0002 | 0.364 | 0.8686 | 0.8617 |
| core + hit_rate_history | 29 | 0.8707 ± 0.0001 | +0.0005 | 0.378 | 0.8652 | +0.0005 | 0.366 | 0.8683 | 0.8620 |
| core + activity_consistency | 31 | 0.8709 ± 0.0000 | +0.0007 | 0.378 | 0.8655 | +0.0009 | 0.366 | 0.8686 | 0.8623 |
| core + tenure | 29 | 0.8702 ± 0.0002 | +0.0001 | 0.376 | 0.8645 | -0.0001 | 0.364 | 0.8674 | 0.8599 |
| core + spend_trend | 29 | 0.8703 ± 0.0003 | +0.0001 | 0.377 | 0.8647 | +0.0000 | 0.365 | 0.8672 | 0.8601 |
| core + calendar | 28 | 0.8703 ± 0.0001 | +0.0001 | 0.377 | 0.8646 | -0.0001 | 0.365 | 0.8674 | 0.8601 |
| core + category_recency | 35 | 0.8703 ± 0.0000 | +0.0002 | 0.377 | 0.8646 | -0.0000 | 0.365 | 0.8675 | 0.8603 |
| core + category_spend_share | 35 | 0.8704 ± 0.0000 | +0.0002 | 0.377 | 0.8644 | -0.0002 | 0.364 | 0.8676 | 0.8599 |
| core + gap_dynamics | 33 | 0.8709 ± 0.0001 | +0.0007 | 0.378 | 0.8654 | +0.0007 | 0.366 | 0.8677 | 0.8602 |
| core + multi_window_trends | 34 | 0.8702 ± 0.0000 | -0.0000 | 0.376 | 0.8648 | +0.0001 | 0.365 | 0.8676 | 0.8601 |
| core + basket_structure | 35 | 0.8702 ± 0.0000 | +0.0000 | 0.377 | 0.8646 | -0.0000 | 0.365 | 0.8674 | 0.8598 |
| core + shopping_time | 31 | 0.8702 ± 0.0001 | -0.0000 | 0.376 | 0.8648 | +0.0001 | 0.365 | 0.8673 | 0.8601 |
| core + store_network | 31 | 0.8702 ± 0.0002 | +0.0001 | 0.377 | 0.8646 | +0.0000 | 0.365 | 0.8672 | 0.8601 |
| core + campaign_history | 32 | 0.8703 ± 0.0001 | +0.0001 | 0.377 | 0.8645 | -0.0001 | 0.364 | 0.8673 | 0.8597 |
| core + all groups (104) | 104 | 0.8715 ± 0.0001 | +0.0013 | 0.379 | 0.8657 | +0.0011 | 0.365 | 0.8699 | 0.8640 |

**Seed noise (std of LGB Val ROC-AUC on the core set): 0.0001.**
Best validation config: `core + all groups (104)` (+0.0013 vs core).

## Spearman correlation of each new feature with `baskets_count_60d` (train set)

High correlation means the signal is largely already captured by the core frequency features.

| Feature | ρ with baskets_count_60d |
| :--- | :---: |
| `active_weeks_12w` | 0.947 |
| `non_gas_baskets_count_30d` | 0.928 |
| `shopping_days_28d` | 0.926 |
| `hist_14d_hit_rate_8w` | 0.917 |
| `max_gap_90d` | -0.872 |
| `spend_60d` | 0.872 |
| `lifetime_trips_per_week` | 0.860 |
| `hist_14d_hit_rate_24w` | 0.849 |
| `personal_return_prob_14d` | 0.847 |
| `mean_gap_180d` | -0.837 |
| `n_observed_gaps` | 0.805 |
| `dept_breadth_90d` | 0.786 |
| `min_gap_90d` | -0.760 |
| `spend_14d` | 0.752 |
| `days_since_last_grocery_dry` | -0.738 |
| `baskets_count_7d` | 0.723 |
| `days_since_last_primary_store_trip` | -0.712 |
| `days_since_last_drug_gm` | -0.706 |
| `days_since_last_dairy_eggs` | -0.704 |
| `days_since_last_bakery_deli` | -0.697 |
| `days_since_last_frozen` | -0.675 |
| `days_since_last_meat_seafood` | -0.672 |
| `spend_7d` | 0.667 |
| `days_since_last_produce` | -0.666 |
| `last_gap` | -0.642 |
| `second_last_gap` | -0.601 |
| `gap_iqr_180d` | -0.600 |
| `n_stores_90d` | 0.583 |
| `max_basket_spend_90d` | 0.562 |
| `trips_ratio_60_vs_180` | 0.492 |
| `n_stores_180d` | 0.470 |
| `spend_ratio_30_vs_180` | 0.469 |
| `std_basket_spend_90d` | 0.461 |
| `avg_basket_spend_30d` | 0.455 |
| `elapsed_vs_max_gap_180d` | -0.454 |
| `days_since_last_gas` | -0.431 |
| `spend_share_90d_gas` | 0.425 |
| `coupon_discount_share_90d` | 0.420 |
| `gas_only_trip_ratio_90d` | 0.419 |
| `trips_ratio_14_vs_90` | 0.418 |
| `coupon_basket_ratio_90d` | 0.388 |
| `spend_trend_30_vs_90` | 0.376 |
| `private_label_share_90d` | 0.374 |
| `campaigns_received_180d` | 0.343 |
| `spend_share_90d_drug_gm` | 0.340 |
| `campaigns_received_total` | 0.335 |
| `spend_share_90d_frozen` | 0.335 |
| `spend_share_90d_produce` | 0.335 |
| `spend_share_90d_dairy_eggs` | 0.309 |
| `spend_share_90d_meat_seafood` | 0.309 |
| `spend_share_90d_bakery_deli` | 0.309 |
| `type_a_campaigns_received_total` | 0.297 |
| `small_basket_ratio_90d` | 0.295 |
| `active_campaign_count` | 0.287 |
| `days_until_active_campaign_end` | 0.286 |
| `gap_trend_last3_vs_median` | -0.273 |
| `avg_distinct_items_90d` | 0.257 |
| `discount_share_90d` | 0.253 |
| `avg_departments_per_basket_90d` | 0.229 |
| `morning_trip_share_90d` | 0.219 |
| `days_since_last_campaign_start` | -0.218 |
| `spend_share_90d_grocery_dry` | 0.218 |
| `cv_inter_trip` | -0.194 |
| `std_trip_hour_90d` | 0.183 |
| `perishable_spend_ratio_90d` | 0.180 |
| `days_since_last_campaign_end` | -0.177 |
| `days_since_last_coupon_redemption` | -0.169 |
| `coupons_redeemed_lifetime` | 0.169 |
| `median_basket_spend_180d` | 0.072 |
| `spend_per_item_90d` | -0.069 |
| `primary_store_trip_share_90d` | 0.060 |
| `evening_trip_share_90d` | 0.055 |
| `avg_trip_hour_90d` | -0.049 |
| `primary_store_display_items` | 0.045 |
| `primary_store_mailer_items` | 0.041 |
| `days_since_first_purchase` | 0.019 |
| `holiday_days_in_window` | -0.011 |
