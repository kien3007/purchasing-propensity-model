# Feature-Group Ablation Report

Core model: the 27 production features. Each row adds one EDA-driven feature group
(`FEATURE_GROUPS` in `src/features/feature_builder.py`). LightGBM metrics are the
mean over 3 seeds. **Decisions use the validation cutoffs
([530, 560, 590]); test cutoffs ([650, 680]) are shown for transparency only.**

| Config | # Features | LGB Val ROC-AUC | Δ Val | LGB Val BSS | LGB Test ROC-AUC | Δ Test | LGB Test BSS | LR Val ROC-AUC | LR Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| core (27) | 27 | 0.8697 ± 0.0001 | +0.0000 | 0.375 | 0.8599 | +0.0000 | 0.349 | 0.8672 | 0.8543 |
| core + category_breadth | 29 | 0.8695 ± 0.0002 | -0.0002 | 0.375 | 0.8600 | +0.0001 | 0.349 | 0.8673 | 0.8544 |
| core + gas_trips | 29 | 0.8698 ± 0.0003 | +0.0001 | 0.376 | 0.8600 | +0.0001 | 0.348 | 0.8671 | 0.8544 |
| core + regularity | 28 | 0.8697 ± 0.0003 | -0.0001 | 0.376 | 0.8600 | +0.0001 | 0.349 | 0.8670 | 0.8547 |
| core + basket_mix | 29 | 0.8700 ± 0.0001 | +0.0003 | 0.376 | 0.8601 | +0.0002 | 0.349 | 0.8673 | 0.8541 |
| core + coupon_campaign | 32 | 0.8698 ± 0.0003 | +0.0001 | 0.376 | 0.8601 | +0.0002 | 0.349 | 0.8665 | 0.8542 |
| core + causal_store | 29 | 0.8697 ± 0.0002 | -0.0001 | 0.375 | 0.8600 | +0.0001 | 0.348 | 0.8672 | 0.8540 |
| core + all groups (41) | 41 | 0.8692 ± 0.0000 | -0.0005 | 0.374 | 0.8599 | +0.0000 | 0.348 | 0.8663 | 0.8546 |

**Seed noise (std of LGB Val ROC-AUC on the core set): 0.0001.**
Best validation config: `core + basket_mix` (+0.0003 vs core).

## Spearman correlation of each new feature with `baskets_count_60d` (train set)

High correlation means the signal is largely already captured by the core frequency features.

| Feature | ρ with baskets_count_60d |
| :--- | :---: |
| `non_gas_baskets_count_30d` | 0.925 |
| `dept_breadth_90d` | 0.786 |
| `gas_only_trip_ratio_90d` | 0.420 |
| `coupon_basket_ratio_90d` | 0.387 |
| `private_label_share_90d` | 0.373 |
| `campaigns_received_180d` | 0.348 |
| `active_campaign_count` | 0.269 |
| `days_until_active_campaign_end` | 0.268 |
| `avg_departments_per_basket_90d` | 0.228 |
| `perishable_spend_ratio_90d` | 0.225 |
| `days_since_last_coupon_redemption` | -0.163 |
| `primary_store_mailer_items` | 0.126 |
| `primary_store_display_items` | 0.120 |
| `cv_inter_trip` | 0.080 |
