# Feature-Group Ablation Report

Core model: the 27 production features. Each row adds one EDA-driven feature group
(`FEATURE_GROUPS` in `src/features/feature_builder.py`). LightGBM metrics are the
mean over 3 seeds. **Decisions use the validation cutoffs
([530, 560, 590]); test cutoffs ([650, 680]) are shown for transparency only.**

| Config | # Features | LGB Val ROC-AUC | Δ Val | LGB Val BSS | LGB Test ROC-AUC | Δ Test | LGB Test BSS | LR Val ROC-AUC | LR Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| core (27) | 27 | 0.8712 ± 0.0001 | +0.0000 | 0.379 | 0.8607 | +0.0000 | 0.350 | 0.8673 | 0.8545 |
| core + category_breadth | 29 | 0.8711 ± 0.0001 | -0.0001 | 0.379 | 0.8608 | +0.0001 | 0.350 | 0.8674 | 0.8545 |
| core + gas_trips | 29 | 0.8712 ± 0.0001 | -0.0000 | 0.379 | 0.8605 | -0.0002 | 0.350 | 0.8672 | 0.8545 |
| core + regularity | 28 | 0.8710 ± 0.0000 | -0.0003 | 0.378 | 0.8609 | +0.0002 | 0.351 | 0.8672 | 0.8547 |
| core + basket_mix | 29 | 0.8711 ± 0.0001 | -0.0001 | 0.379 | 0.8604 | -0.0003 | 0.350 | 0.8674 | 0.8543 |
| core + coupon_campaign | 32 | 0.8713 ± 0.0001 | +0.0001 | 0.379 | 0.8607 | -0.0000 | 0.350 | 0.8667 | 0.8545 |
| core + causal_store | 29 | 0.8711 ± 0.0001 | -0.0001 | 0.379 | 0.8603 | -0.0004 | 0.349 | 0.8673 | 0.8543 |
| core + personal_survival | 29 | 0.8713 ± 0.0002 | +0.0001 | 0.379 | 0.8612 | +0.0004 | 0.351 | 0.8687 | 0.8590 |
| core + hit_rate_history | 29 | 0.8710 ± 0.0002 | -0.0002 | 0.379 | 0.8612 | +0.0005 | 0.351 | 0.8683 | 0.8578 |
| core + activity_consistency | 31 | 0.8703 ± 0.0002 | -0.0009 | 0.377 | 0.8605 | -0.0002 | 0.350 | 0.8681 | 0.8574 |
| core + tenure | 29 | 0.8714 ± 0.0001 | +0.0001 | 0.379 | 0.8614 | +0.0007 | 0.352 | 0.8669 | 0.8541 |
| core + spend_trend | 29 | 0.8711 ± 0.0001 | -0.0002 | 0.378 | 0.8601 | -0.0006 | 0.349 | 0.8675 | 0.8544 |
| core + calendar | 28 | 0.8711 ± 0.0001 | -0.0001 | 0.379 | 0.8609 | +0.0002 | 0.351 | 0.8673 | 0.8545 |
| core + all groups (54) | 54 | 0.8704 ± 0.0002 | -0.0009 | 0.378 | 0.8616 | +0.0009 | 0.353 | 0.8676 | 0.8596 |

**Seed noise (std of LGB Val ROC-AUC on the core set): 0.0001.**
Best validation config: `core + tenure` (+0.0001 vs core).

## Spearman correlation of each new feature with `baskets_count_60d` (train set)

High correlation means the signal is largely already captured by the core frequency features.

| Feature | ρ with baskets_count_60d |
| :--- | :---: |
| `active_weeks_12w` | 0.947 |
| `non_gas_baskets_count_30d` | 0.927 |
| `shopping_days_28d` | 0.924 |
| `hist_14d_hit_rate_8w` | 0.915 |
| `n_observed_gaps` | 0.905 |
| `max_gap_90d` | -0.872 |
| `personal_return_prob_14d` | 0.866 |
| `lifetime_trips_per_week` | 0.860 |
| `hist_14d_hit_rate_24w` | 0.844 |
| `dept_breadth_90d` | 0.785 |
| `last_gap` | -0.660 |
| `gas_only_trip_ratio_90d` | 0.420 |
| `coupon_basket_ratio_90d` | 0.387 |
| `spend_trend_30_vs_90` | 0.379 |
| `private_label_share_90d` | 0.373 |
| `campaigns_received_180d` | 0.348 |
| `active_campaign_count` | 0.269 |
| `days_until_active_campaign_end` | 0.268 |
| `discount_share_90d` | 0.247 |
| `avg_departments_per_basket_90d` | 0.228 |
| `perishable_spend_ratio_90d` | 0.224 |
| `days_since_last_coupon_redemption` | -0.163 |
| `primary_store_mailer_items` | 0.126 |
| `primary_store_display_items` | 0.120 |
| `cv_inter_trip` | -0.116 |
| `days_since_first_purchase` | 0.020 |
| `holiday_days_in_window` | -0.011 |
