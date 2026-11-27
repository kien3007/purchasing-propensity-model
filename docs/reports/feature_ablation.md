# Feature-Group Ablation Report (leave one group out)

Start: all 200 features (LightGBM validation ROC-AUC 0.8424 ± 0.0001 over
3 seeds; Logistic 0.8394). Each row removes ONE group (`ALL_GROUPS` in
`src/features/feature_builder.py`). **Drop** = full score minus score without the group: positive means the group
carries information that the other groups cannot replace. **Decisions use the validation cutoffs
(501..592); test cutoffs are shown for transparency only.**

| Removed group | # Features in group | LGB Val ROC-AUC | Drop (Val) | Drop (Test) | LR Drop (Val) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| demographics | 7 | 0.8410 | +0.0015 | -0.0008 | +0.0012 |
| window_frequency | 10 | 0.8422 | +0.0002 | -0.0001 | -0.0000 |
| elapsed_vs_cycle | 6 | 0.8422 | +0.0002 | -0.0000 | +0.0004 |
| tenure | 2 | 0.8423 | +0.0002 | -0.0001 | +0.0000 |
| gap_distribution | 11 | 0.8423 | +0.0002 | +0.0000 | -0.0002 |
| window_ratios | 6 | 0.8423 | +0.0002 | -0.0001 | +0.0000 |
| price_promo | 8 | 0.8423 | +0.0001 | -0.0000 | -0.0000 |
| base_recency_cycle | 5 | 0.8423 | +0.0001 | -0.0000 | +0.0001 |
| category_recency | 8 | 0.8423 | +0.0001 | -0.0001 | +0.0000 |
| personal_survival | 2 | 0.8423 | +0.0001 | -0.0000 | +0.0004 |
| category_spend_share | 8 | 0.8423 | +0.0001 | -0.0000 | +0.0001 |
| category_activity | 9 | 0.8423 | +0.0001 | -0.0000 | +0.0000 |
| spend_trend | 2 | 0.8423 | +0.0001 | -0.0001 | +0.0000 |
| category_breadth | 2 | 0.8424 | +0.0001 | -0.0000 | +0.0001 |
| weekly_activity | 7 | 0.8424 | +0.0001 | -0.0001 | +0.0002 |
| store_more | 4 | 0.8424 | +0.0001 | -0.0001 | -0.0000 |
| basket_more | 8 | 0.8424 | +0.0001 | -0.0000 | -0.0001 |
| trend_slopes | 3 | 0.8424 | +0.0001 | -0.0001 | +0.0000 |
| gas_trips | 2 | 0.8424 | +0.0001 | -0.0000 | -0.0000 |
| gap_dynamics | 6 | 0.8424 | +0.0001 | -0.0000 | +0.0000 |
| coupon_campaign | 5 | 0.8424 | +0.0000 | -0.0001 | +0.0001 |
| hit_rate_history | 2 | 0.8424 | +0.0000 | +0.0000 | +0.0000 |
| decayed_activity | 4 | 0.8424 | +0.0000 | -0.0000 | +0.0000 |
| base_marketing | 2 | 0.8424 | +0.0000 | +0.0000 | -0.0000 |
| campaign_history | 5 | 0.8424 | +0.0000 | -0.0001 | -0.0000 |
| weekday_pattern | 2 | 0.8424 | +0.0000 | -0.0001 | +0.0000 |
| calendar | 1 | 0.8424 | +0.0000 | -0.0000 | +0.0000 |
| time_more | 2 | 0.8424 | +0.0000 | -0.0001 | +0.0000 |
| basket_mix | 2 | 0.8424 | +0.0000 | -0.0001 | +0.0000 |
| tenure_more | 3 | 0.8424 | +0.0000 | -0.0000 | -0.0001 |
| activity_consistency | 4 | 0.8424 | +0.0000 | -0.0001 | +0.0001 |
| dept_breadth_more | 3 | 0.8424 | +0.0000 | -0.0000 | +0.0000 |
| base_frequency | 6 | 0.8424 | +0.0000 | -0.0001 | +0.0000 |
| campaign_more | 6 | 0.8424 | +0.0000 | -0.0001 | -0.0001 |
| base_spend_basket | 6 | 0.8424 | +0.0000 | -0.0000 | -0.0000 |
| basket_structure | 8 | 0.8424 | +0.0000 | -0.0001 | +0.0000 |
| store_network | 4 | 0.8424 | -0.0000 | -0.0001 | +0.0001 |
| multi_window_trends | 7 | 0.8424 | -0.0000 | -0.0001 | +0.0002 |
| hit_rate_more | 4 | 0.8425 | -0.0000 | -0.0000 | +0.0000 |
| shopping_time | 4 | 0.8425 | -0.0000 | -0.0000 | +0.0000 |
| causal_store | 2 | 0.8425 | -0.0000 | +0.0000 | -0.0000 |
| regularity | 1 | 0.8425 | -0.0001 | +0.0000 | +0.0000 |
| base_store | 1 | 0.8425 | -0.0001 | -0.0001 | +0.0000 |

**Seed noise (std of LGB Val ROC-AUC on the full set): 0.0001.** Groups whose removal lowers the score by more
than twice the noise: `demographics`.
