# Statistical filter over the full feature pool (train cutoffs)

Pool: **254** candidates. Dropped 2 near-constant (> 99% one value) and 66 near-duplicates (|Spearman| > 0.95; of each pair the feature with the higher mutual information with the label is kept). **Kept: 186** (`SELECTED_FEATURES` in `src/features/production.py`).

| Origin | Candidates | Kept |
| :--- | :---: | :---: |
| Original pool | 200 | 155 |
| EDA-derived (`eda_*` groups) | 54 | 31 |

| Group | Candidates | Kept | Dropped |
| :--- | :---: | :---: | :---: |
| eda_overdue | 13 | 7 | 6 |
| window_frequency | 10 | 4 | 6 |
| eda_freq_recency | 7 | 1 | 6 |
| weekly_activity | 7 | 3 | 4 |
| base_frequency | 6 | 2 | 4 |
| eda_spend_intensity | 8 | 5 | 3 |
| price_promo | 8 | 5 | 3 |
| eda_week_rhythm | 7 | 4 | 3 |
| decayed_activity | 4 | 1 | 3 |
| eda_regularity | 11 | 9 | 2 |
| basket_structure | 8 | 6 | 2 |
| multi_window_trends | 7 | 5 | 2 |
| base_spend_basket | 6 | 4 | 2 |
| elapsed_vs_cycle | 6 | 4 | 2 |
| campaign_history | 5 | 3 | 2 |
| coupon_campaign | 5 | 3 | 2 |
| activity_consistency | 4 | 2 | 2 |
| eda_campaign | 4 | 2 | 2 |
| base_marketing | 2 | 0 | 2 |
| gap_distribution | 11 | 10 | 1 |
| basket_more | 8 | 7 | 1 |
| category_spend_share | 8 | 7 | 1 |
| campaign_more | 6 | 5 | 1 |
| base_recency_cycle | 5 | 4 | 1 |
| hit_rate_more | 4 | 3 | 1 |
| eda_tenure | 3 | 2 | 1 |
| gas_trips | 2 | 1 | 1 |
| personal_survival | 2 | 1 | 1 |
| tenure | 2 | 1 | 1 |
| category_activity | 9 | 9 | 0 |
| category_recency | 8 | 8 | 0 |
| demographics | 7 | 7 | 0 |
| gap_dynamics | 6 | 6 | 0 |
| window_ratios | 6 | 6 | 0 |
| shopping_time | 4 | 4 | 0 |
| store_more | 4 | 4 | 0 |
| store_network | 4 | 4 | 0 |
| dept_breadth_more | 3 | 3 | 0 |
| tenure_more | 3 | 3 | 0 |
| trend_slopes | 3 | 3 | 0 |
| basket_mix | 2 | 2 | 0 |
| category_breadth | 2 | 2 | 0 |
| causal_store | 2 | 2 | 0 |
| hit_rate_history | 2 | 2 | 0 |
| spend_trend | 2 | 2 | 0 |
| time_more | 2 | 2 | 0 |
| weekday_pattern | 2 | 2 | 0 |
| base_store | 1 | 1 | 0 |
| calendar | 1 | 1 | 0 |
| eda_demographic_flag | 1 | 1 | 0 |
| regularity | 1 | 1 | 0 |

Per-feature detail: `full_pool_selection.csv`.
