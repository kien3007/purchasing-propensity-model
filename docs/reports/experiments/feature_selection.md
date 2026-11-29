> **Lưu ý (lịch sử):** quy trình chọn 4 bước (200 → 45) của phiên bản trước, không còn dùng. Mô hình hiện tại chỉ dùng bước lọc thống kê trên kho 254 → 186, xem `full_pool_selection.md`.

# Multi-stage feature selection over 200 candidate features (validation cutoffs)

All 200 features: 0.8424. **Chosen**: `top 50 minus non-helpful` (45 features, 0.8423, -0.0001 vs all). Seed noise of validation ROC-AUC: 0.0001 (median std over 3 seeds); tolerance 0.0002.

### Selection funnel

| step | n_features | val_roc_auc | rule |
| --- | --- | --- | --- |
| Pool | 200 | 0.8424 | every feature built |
| 1. Statistical filter | 155 | 0.8423 | drop 1 near-constant (> 99% one value), 44 near-duplicates (|rho| > 0.95) |
| 2-3. Gain ranking + top-k | 50 | 0.8422 | smallest top-k within 0.0002 of the best top-k (0.8424) |
| 4. Permutation refine | 45 | 0.8423 | keep features whose shuffling clearly lowers validation ROC-AUC (mean - 2 SE > 0) |
| Chosen | 45 | 0.8423 | `top 50 minus non-helpful` |

Top 35 features by gain (LightGBM on the filtered set, mean of 3 seeds):

| index | gain | share_pct | group | permutation_drop |
| --- | --- | --- | --- | --- |
| decayed_trips_hl30 | 272082.4444 | 49.8601 | decayed_activity | 0.0280 |
| hist_hit_rate_8w | 85774.3710 | 15.7185 | hit_rate_history | 0.0016 |
| personal_return_prob | 41987.5408 | 7.6944 | personal_survival | 0.0031 |
| shopping_days_28d | 30118.6304 | 5.5193 | activity_consistency | 0.0011 |
| expected_days_to_next_trip | 8261.7907 | 1.5140 | elapsed_vs_cycle | 0.0003 |
| shopping_days_180d | 7895.7505 | 1.4469 | window_frequency | 0.0001 |
| share_gaps_within_h_180d | 6828.8027 | 1.2514 | gap_distribution | 0.0003 |
| std_gap_90d | 6779.1304 | 1.2423 | gap_distribution | 0.0003 |
| category_days_30d_grocery_dry | 6223.0486 | 1.1404 | category_activity | 0.0001 |
| classification_3 | 4977.7113 | 0.9122 | demographics | 0.0020 |
| max_gap_90d | 4661.9853 | 0.8543 | activity_consistency | 0.0002 |
| mean_gap_90d | 4165.5149 | 0.7633 | gap_distribution | 0.0001 |
| elapsed_vs_median_gap_90d | 3594.9970 | 0.6588 | elapsed_vs_cycle | 0.0003 |
| days_since_last_basket | 3563.6214 | 0.6530 | base_recency_cycle | 0.0001 |
| median_gap_90d | 3369.2602 | 0.6174 | gap_distribution | 0.0002 |
| urgency_ratio | 3048.2021 | 0.5586 | base_recency_cycle | 0.0007 |
| days_since_last_perishable | 3020.0440 | 0.5534 | base_recency_cycle | 0.0000 |
| hist_hit_rate_52w | 2740.5087 | 0.5022 | hit_rate_more | 0.0002 |
| days_since_last_dairy_eggs | 2666.3537 | 0.4886 | category_recency | 0.0007 |
| n_categories_30d | 1855.5389 | 0.3400 | category_activity | 0.0000 |
| shopping_days_14d | 1638.8435 | 0.3003 | window_frequency | 0.0003 |
| gap_iqr_180d | 1492.9855 | 0.2736 | gap_dynamics | 0.0001 |
| classification_1 | 1289.8296 | 0.2364 | demographics | 0.0001 |
| spend_60d | 1277.5514 | 0.2341 | multi_window_trends | 0.0000 |
| elapsed_minus_mean_gap_180d | 1241.8768 | 0.2276 | elapsed_vs_cycle | 0.0003 |
| primary_store_mailer_items | 1214.9447 | 0.2226 | causal_store | 0.0001 |
| KID_CATEGORY_DESC | 1136.2332 | 0.2082 | demographics | 0.0001 |
| active_week_share_lifetime | 1134.9664 | 0.2080 | tenure_more | 0.0000 |
| discount_share_30d | 1000.7856 | 0.1834 | price_promo | 0.0000 |
| cv_inter_trip | 777.7941 | 0.1425 | regularity | 0.0002 |
| category_days_30d_dairy_eggs | 777.7093 | 0.1425 | category_activity | 0.0001 |
| mean_trips_per_active_week_26w | 724.5648 | 0.1328 | weekly_activity | 0.0002 |
| gap_p90_life | 685.5438 | 0.1256 | gap_distribution | 0.0000 |
| elapsed_vs_max_gap_180d | 667.7395 | 0.1224 | gap_dynamics | 0.0002 |
| spend_30d | 612.9346 | 0.1123 | base_spend_basket | 0.0000 |

| stage | config | n_features | val_roc_auc | val_roc_auc_seed_std | delta_vs_all |
| --- | --- | --- | --- | --- | --- |
| baseline | all (200) | 200 | 0.8424 | 0.0001 | 0.0000 |
| 1. statistical filter | filtered (155) | 155 | 0.8423 | 0.0001 | -0.0002 |
| 3. top-k by gain | top 10 | 10 | 0.8405 | 0.0000 | -0.0020 |
| 3. top-k by gain | top 15 | 15 | 0.8411 | 0.0001 | -0.0014 |
| 3. top-k by gain | top 20 | 20 | 0.8416 | 0.0000 | -0.0009 |
| 3. top-k by gain | top 25 | 25 | 0.8417 | 0.0000 | -0.0007 |
| 3. top-k by gain | top 30 | 30 | 0.8419 | 0.0000 | -0.0006 |
| 3. top-k by gain | top 35 | 35 | 0.8420 | 0.0000 | -0.0005 |
| 3. top-k by gain | top 40 | 40 | 0.8421 | 0.0000 | -0.0003 |
| 3. top-k by gain | top 50 | 50 | 0.8422 | 0.0001 | -0.0002 |
| 3. top-k by gain | top 60 | 60 | 0.8422 | 0.0000 | -0.0002 |
| 3. top-k by gain | top 75 | 75 | 0.8423 | 0.0001 | -0.0002 |
| 3. top-k by gain | top 100 | 100 | 0.8424 | 0.0000 | -0.0000 |
| 3. top-k by gain | top 125 | 125 | 0.8423 | 0.0001 | -0.0001 |
| 3. top-k by gain | top 150 | 150 | 0.8424 | 0.0001 | -0.0001 |
| 4. permutation refine | top 50 minus non-helpful | 45 | 0.8423 | 0.0001 | -0.0001 |
