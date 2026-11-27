# Multi-stage feature selection over 200 candidate features (validation cutoffs)

Core: 0.8405. **Chosen**: `top 100 minus non-helpful` (87 features, 0.8426, +0.0020 vs core).

### Selection funnel

| step | n_features | rule |
| --- | --- | --- |
| Pool | 200 | 27 core + 173 research |
| 1. Statistical filter | 155 | drop 1 near-constant (> 99% one value), 44 near-duplicates (|rho| > 0.95) |
| 2-3. Gain ranking + top-k | 100 | best top-k on validation (0.8424) |
| 4. Permutation refine | 87 | keep features whose shuffling lowers validation ROC-AUC (0.8426) |
| Chosen | 87 | `top 100 minus non-helpful` |

Top 35 features by gain (LightGBM on the filtered set, mean of 3 seeds):

| index | gain | share_pct | group | permutation_drop |
| --- | --- | --- | --- | --- |
| decayed_trips_hl30 | 281752.3354 | 51.9407 | decayed_activity | 0.0306 |
| hist_hit_rate_8w | 83606.7822 | 15.4128 | hit_rate_history | 0.0016 |
| personal_return_prob | 42307.0882 | 7.7993 | personal_survival | 0.0024 |
| shopping_days_28d | 29662.7384 | 5.4683 | activity_consistency | 0.0011 |
| expected_days_to_next_trip | 7380.2857 | 1.3605 | elapsed_vs_cycle | 0.0004 |
| share_gaps_within_h_180d | 6667.1156 | 1.2291 | gap_distribution | 0.0003 |
| std_gap_90d | 6644.6573 | 1.2249 | gap_distribution | 0.0003 |
| category_days_30d_grocery_dry | 6155.1317 | 1.1347 | category_activity | 0.0001 |
| classification_3 | 4856.1016 | 0.8952 | core | 0.0020 |
| mean_gap_90d | 4304.2331 | 0.7935 | gap_distribution | 0.0001 |
| max_gap_90d | 4161.5664 | 0.7672 | activity_consistency | 0.0001 |
| elapsed_vs_median_gap_90d | 3336.1048 | 0.6150 | elapsed_vs_cycle | 0.0003 |
| median_gap_90d | 3321.1886 | 0.6123 | gap_distribution | 0.0002 |
| urgency_ratio | 3044.6190 | 0.5613 | core | 0.0005 |
| days_since_last_perishable | 2948.5412 | 0.5436 | core | 0.0000 |
| days_since_last_basket | 2811.5024 | 0.5183 | core | 0.0000 |
| days_since_last_dairy_eggs | 2751.0104 | 0.5071 | category_recency | 0.0004 |
| shopping_days_180d | 2649.8382 | 0.4885 | window_frequency | 0.0001 |
| hist_hit_rate_52w | 2456.7375 | 0.4529 | hit_rate_more | 0.0002 |
| shopping_days_14d | 1723.2982 | 0.3177 | window_frequency | 0.0002 |
| n_categories_30d | 1699.8216 | 0.3134 | category_activity | -0.0000 |
| gap_iqr_180d | 1482.9285 | 0.2734 | gap_dynamics | 0.0000 |
| classification_1 | 1462.4835 | 0.2696 | core | 0.0001 |
| elapsed_minus_mean_gap_180d | 1377.8845 | 0.2540 | elapsed_vs_cycle | 0.0003 |
| active_week_share_lifetime | 1224.8269 | 0.2258 | tenure_more | 0.0000 |
| spend_60d | 1123.6466 | 0.2071 | multi_window_trends | 0.0001 |
| primary_store_mailer_items | 1064.4980 | 0.1962 | causal_store | 0.0000 |
| KID_CATEGORY_DESC | 1018.3639 | 0.1877 | core | 0.0001 |
| discount_share_30d | 970.7642 | 0.1790 | price_promo | 0.0000 |
| personal_return_prob_raw | 828.6937 | 0.1528 | elapsed_vs_cycle | 0.0000 |
| category_days_30d_dairy_eggs | 797.5423 | 0.1470 | category_activity | 0.0001 |
| mean_trips_per_active_week_26w | 717.4667 | 0.1323 | weekly_activity | 0.0003 |
| days_since_last_produce | 676.3678 | 0.1247 | category_recency | 0.0000 |
| gap_p90_life | 668.5507 | 0.1232 | gap_distribution | -0.0000 |
| cv_inter_trip | 654.6372 | 0.1207 | regularity | 0.0002 |

| stage | config | n_features | val_roc_auc | delta_vs_core |
| --- | --- | --- | --- | --- |
| baseline | core (27) | 27 | 0.8405 | 0.0000 |
| baseline | all (200) | 200 | 0.8424 | 0.0019 |
| 1. statistical filter | filtered (155) | 155 | 0.8423 | 0.0018 |
| 3. top-k by gain | top 10 | 10 | 0.8405 | -0.0000 |
| 3. top-k by gain | top 15 | 15 | 0.8412 | 0.0007 |
| 3. top-k by gain | top 20 | 20 | 0.8416 | 0.0011 |
| 3. top-k by gain | top 27 | 27 | 0.8418 | 0.0012 |
| 3. top-k by gain | top 35 | 35 | 0.8420 | 0.0015 |
| 3. top-k by gain | top 50 | 50 | 0.8423 | 0.0018 |
| 3. top-k by gain | top 75 | 75 | 0.8423 | 0.0018 |
| 3. top-k by gain | top 100 | 100 | 0.8424 | 0.0019 |
| 3. top-k by gain | top 125 | 125 | 0.8424 | 0.0018 |
| 3. top-k by gain | top 150 | 150 | 0.8424 | 0.0019 |
| 4. permutation refine | top 100 minus non-helpful | 87 | 0.8426 | 0.0020 |
