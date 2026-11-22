# Feature-Group Ablation Report

Core model: the 28 production features. Each row adds one EDA-driven feature group
(`FEATURE_GROUPS` in `src/features/feature_builder.py`). LightGBM metrics are the
mean over 3 seeds. **Decisions use the validation cutoffs
([530, 560, 590]); test cutoffs ([650, 680]) are shown for transparency only.**

| Config | # Features | LGB Val ROC-AUC | Δ Val | LGB Val BSS | LGB Test ROC-AUC | Δ Test | LGB Test BSS | LR Val ROC-AUC | LR Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| core (28) | 28 | 0.8697 ± 0.0002 | +0.0000 | 0.375 | 0.8602 | +0.0000 | 0.350 | 0.8645 | 0.8556 |
| core + category_breadth | 30 | 0.8693 ± 0.0001 | -0.0004 | 0.375 | 0.8602 | +0.0000 | 0.349 | 0.8645 | 0.8557 |
| core + gas_trips | 30 | 0.8696 ± 0.0002 | -0.0001 | 0.375 | 0.8599 | -0.0003 | 0.349 | 0.8644 | 0.8556 |
| core + regularity | 29 | 0.8693 ± 0.0003 | -0.0004 | 0.375 | 0.8605 | +0.0003 | 0.350 | 0.8645 | 0.8563 |
| core + basket_mix | 30 | 0.8698 ± 0.0001 | +0.0001 | 0.376 | 0.8598 | -0.0004 | 0.348 | 0.8647 | 0.8555 |
| core + coupon_campaign | 33 | 0.8697 ± 0.0002 | +0.0000 | 0.376 | 0.8600 | -0.0002 | 0.349 | 0.8638 | 0.8556 |
| core + causal_store | 30 | 0.8692 ± 0.0003 | -0.0004 | 0.374 | 0.8599 | -0.0004 | 0.348 | 0.8645 | 0.8554 |
| core + all groups (42) | 42 | 0.8694 ± 0.0003 | -0.0003 | 0.375 | 0.8597 | -0.0005 | 0.348 | 0.8637 | 0.8560 |

**Seed noise (std of LGB Val ROC-AUC on the core set): 0.0002.**
Best validation config: `core + basket_mix` (+0.0001 vs core).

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
