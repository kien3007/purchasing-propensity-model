"""
Production feature set and the extractor that produces it.

SELECTED_FEATURES = the full candidate pool of 254 point-in-time features (ALL_GROUPS in
src/features/feature_builder.py: 200 features from the EDA findings and retail practice, plus 54
round-5 eda_* features derived directly from the EDA) after the statistical filter only, computed on the
train cutoffs (src/experiments/pool_selection.py -> statistical_filter):
  a. near-constant: 2 feature(s) whose most frequent value covers > 99% of rows dropped;
  b. near-duplicates: 66 features with |Spearman rho| > 0.95 to a feature with higher mutual information
     with the label dropped.
254 -> 186 features. The OOT test cutoffs were never used.

MODEL_FEATURES = the 75 features the models are trained on: the top 75 of SELECTED_FEATURES by LightGBM Tree Gain
(mean of 5 seeds, train cutoffs only); the validation cutoffs only chose k = 75, the smallest k whose validation
ROC-AUC is within 0.0002 of the best (src/experiments/model_based_selection.py). Same column order as SELECTED_FEATURES.
"""
from typing import Dict, List

import pandas as pd

from src.config.settings import time_config
from src.data.loader import DataLoader, build_household_category_days, build_household_department_days
from src.features.feature_builder import PointInTimeFeatureExtractor
from src.features.labels import FEATURE_LABELS_VI

SELECTED_FEATURES: List[str] = [
    # base_recency_cycle
    "days_since_last_basket", "days_since_last_perishable", "std_inter_trip", "urgency_ratio",
    # base_frequency
    "baskets_count_30d", "frequency_momentum_30_vs_90",
    # base_spend_basket
    "spend_30d", "aov_90d", "avg_items_per_basket_90d", "perishable_basket_ratio_90d",
    # base_store
    "store_loyalty_index",
    # category_breadth
    "dept_breadth_90d", "avg_departments_per_basket_90d",
    # gas_trips
    "gas_only_trip_ratio_90d",
    # regularity
    "cv_inter_trip",
    # basket_mix
    "private_label_share_90d", "perishable_spend_ratio_90d",
    # coupon_campaign
    "coupon_basket_ratio_90d", "days_since_last_coupon_redemption", "days_until_active_campaign_end",
    # causal_store
    "primary_store_display_items", "primary_store_mailer_items",
    # personal_survival
    "personal_return_prob",
    # hit_rate_history
    "hist_hit_rate_24w", "hist_hit_rate_8w",
    # activity_consistency
    "max_gap_90d", "last_gap",
    # tenure
    "days_since_first_purchase",
    # spend_trend
    "spend_trend_30_vs_90", "discount_share_90d",
    # calendar
    "holiday_days_in_window",
    # category_recency
    "days_since_last_produce", "days_since_last_meat_seafood", "days_since_last_dairy_eggs",
    "days_since_last_bakery_deli", "days_since_last_frozen", "days_since_last_grocery_dry",
    "days_since_last_drug_gm", "days_since_last_gas",
    # category_spend_share
    "spend_share_90d_produce", "spend_share_90d_meat_seafood", "spend_share_90d_dairy_eggs",
    "spend_share_90d_bakery_deli", "spend_share_90d_frozen", "spend_share_90d_grocery_dry",
    "spend_share_90d_drug_gm",
    # gap_dynamics
    "min_gap_90d", "mean_gap_180d", "gap_trend_last3_vs_median", "second_last_gap", "gap_iqr_180d",
    "elapsed_vs_max_gap_180d",
    # multi_window_trends
    "spend_7d", "spend_14d", "spend_60d", "trips_ratio_60_vs_180", "spend_ratio_30_vs_180",
    # basket_structure
    "avg_distinct_items_90d", "max_basket_spend_90d", "std_basket_spend_90d", "median_basket_spend_180d",
    "small_basket_ratio_90d", "spend_per_item_90d",
    # shopping_time
    "avg_trip_hour_90d", "std_trip_hour_90d", "morning_trip_share_90d", "evening_trip_share_90d",
    # store_network
    "n_stores_90d", "n_stores_180d", "primary_store_trip_share_90d", "days_since_last_primary_store_trip",
    # campaign_history
    "type_a_campaigns_received_total", "days_since_last_campaign_start", "days_since_last_campaign_end",
    # window_frequency
    "shopping_days_7d", "shopping_days_14d", "spend_120d", "baskets_count_365d",
    # weekly_activity
    "current_active_week_streak", "longest_inactive_week_streak_26w", "mean_trips_per_active_week_26w",
    # hit_rate_more
    "hist_hit_rate_4w", "hist_hit_rate_52w", "hist_hit_rate_trend_8w_vs_52w",
    # decayed_activity
    "decayed_trips_hl30",
    # trend_slopes
    "weekly_trips_slope_12w", "weekly_trips_slope_26w", "weekly_spend_slope_12w",
    # window_ratios
    "trips_ratio_7_vs_30", "trips_ratio_30_vs_365", "days_ratio_14_vs_90", "spend_ratio_7_vs_30",
    "spend_ratio_90_vs_365", "aov_ratio_30_vs_365",
    # gap_distribution
    "gap_p90_life", "mean_gap_90d", "std_gap_90d", "median_gap_90d", "median_gap_365d", "max_gap_365d",
    "gap_skew_life", "n_long_gaps_365d", "share_gaps_within_h_life", "share_gaps_within_h_180d",
    # elapsed_vs_cycle
    "elapsed_vs_median_gap_90d", "elapsed_minus_mean_gap_180d", "personal_return_prob_raw",
    "expected_days_to_next_trip",
    # weekday_pattern
    "dow_entropy_180d", "top_dow_share_180d",
    # basket_more
    "avg_items_per_basket_30d", "avg_items_per_basket_365d", "std_basket_items_90d", "large_basket_ratio_90d",
    "last_basket_spend", "last_basket_items", "last_basket_vs_avg_spend",
    # category_activity
    "category_days_30d_produce", "category_days_30d_meat_seafood", "category_days_30d_dairy_eggs",
    "category_days_30d_bakery_deli", "category_days_30d_frozen", "category_days_30d_grocery_dry",
    "category_days_30d_drug_gm", "n_categories_30d", "n_categories_90d",
    # dept_breadth_more
    "dept_breadth_30d", "dept_breadth_365d", "new_depts_90d",
    # price_promo
    "discount_share_30d", "discount_share_365d", "coupon_basket_ratio_365d", "private_label_share_365d",
    "perishable_spend_ratio_30d",
    # campaign_more
    "active_type_a", "type_b_campaigns_received_total", "active_type_b", "type_c_campaigns_received_total",
    "campaign_days_covered_90d",
    # store_more
    "n_stores_30d", "primary_store_trip_share_365d", "days_since_last_other_store_trip",
    "new_store_trip_share_90d",
    # time_more
    "avg_trip_hour_365d", "std_trip_hour_365d",
    # tenure_more
    "lifetime_spend", "lifetime_spend_per_week", "active_week_share_lifetime",
    # eda_freq_recency
    "shopdays_x_recency_90d",
    # eda_regularity
    "cv_gap_30d", "cv_gap_60d", "cv_gap_90d", "cv_gap_180d", "cv_gap_last5", "gap_mad_ratio_90d",
    "gap_mad_ratio_180d", "cv_weekly_trips_12w", "cv_weekly_trips_52w",
    # eda_week_rhythm
    "share_weeks_multi_trip_26w", "std_weekly_trips_26w", "median_weekly_trips_26w", "cv_weekly_spend_26w",
    # eda_overdue
    "overdue_days_vs_median_90d", "overdue_days_vs_median_180d", "overdue_days_vs_median_365d",
    "is_overdue_median_90d", "elapsed_z_90d", "elapsed_z_180d", "overdue_days_vs_p75_life",
    # eda_spend_intensity
    "spend_per_shopping_day_30d", "spend_per_shopping_day_180d", "spend_per_shopping_day_365d",
    "depts_per_trip_30d", "depts_per_trip_365d",
    # eda_tenure
    "first_purchase_day", "recent_vs_lifetime_weekly_trips",
    # eda_campaign
    "days_since_first_campaign", "campaigns_per_trip_365d",
    # eda_demographic_flag
    "has_demographics",
    # demographics
    "classification_1", "classification_2", "classification_3", "HOMEOWNER_DESC", "classification_4",
    "classification_5", "KID_CATEGORY_DESC",
]


# Short Vietnamese labels (figures, reports, slides)
MODEL_FEATURES: List[str] = [
    "days_since_last_basket", "days_since_last_perishable", "std_inter_trip", "urgency_ratio",
    "baskets_count_30d", "frequency_momentum_30_vs_90", "spend_30d", "cv_inter_trip", "private_label_share_90d",
    "primary_store_display_items", "primary_store_mailer_items", "personal_return_prob", "hist_hit_rate_24w",
    "hist_hit_rate_8w", "max_gap_90d", "last_gap", "days_since_first_purchase", "spend_trend_30_vs_90",
    "days_since_last_produce", "days_since_last_dairy_eggs", "days_since_last_frozen",
    "days_since_last_grocery_dry", "spend_share_90d_produce", "mean_gap_180d", "gap_trend_last3_vs_median",
    "gap_iqr_180d", "spend_14d", "trips_ratio_60_vs_180", "spend_ratio_30_vs_180", "std_trip_hour_90d",
    "shopping_days_14d", "hist_hit_rate_52w", "decayed_trips_hl30", "weekly_trips_slope_12w",
    "weekly_trips_slope_26w", "days_ratio_14_vs_90", "spend_ratio_7_vs_30", "aov_ratio_30_vs_365",
    "gap_p90_life", "mean_gap_90d", "std_gap_90d", "median_gap_90d", "share_gaps_within_h_life",
    "share_gaps_within_h_180d", "elapsed_vs_median_gap_90d", "personal_return_prob_raw",
    "expected_days_to_next_trip", "last_basket_spend", "last_basket_vs_avg_spend",
    "category_days_30d_grocery_dry", "discount_share_30d", "perishable_spend_ratio_30d", "avg_trip_hour_365d",
    "std_trip_hour_365d", "active_week_share_lifetime", "shopdays_x_recency_90d", "cv_gap_30d", "cv_gap_60d",
    "cv_gap_180d", "cv_gap_last5", "cv_weekly_trips_12w", "cv_weekly_trips_52w", "std_weekly_trips_26w",
    "median_weekly_trips_26w", "cv_weekly_spend_26w", "overdue_days_vs_median_90d",
    "overdue_days_vs_median_180d", "overdue_days_vs_median_365d", "elapsed_z_90d", "elapsed_z_180d",
    "overdue_days_vs_p75_life", "has_demographics", "classification_1", "classification_3", "KID_CATEGORY_DESC",
]


FEATURE_VI: Dict[str, str] = {f: FEATURE_LABELS_VI[f] for f in SELECTED_FEATURES}  # covers MODEL_FEATURES too


def make_extractor(raw: Dict[str, pd.DataFrame], baskets: pd.DataFrame) -> PointInTimeFeatureExtractor:
    """Extractor that emits the full 254-feature pool (core + every research group, with side tables)."""
    campaigns = raw["campaigns"].merge(raw["campaign_desc"], on="CAMPAIGN", how="inner")
    return PointInTimeFeatureExtractor(
        baskets_df=baskets,
        campaigns_df=campaigns,
        redemptions_df=raw["redemptions"],
        demographics_df=raw["demographics"],
        lookback_days=time_config.observation_window_days,
        household_dept_days_df=build_household_department_days(raw["transactions"], raw["products"]),
        causal_store_week_df=DataLoader.load_causal_store_week(),
        extended_features=True,
        household_category_days_df=build_household_category_days(raw["transactions"], raw["products"]),
    )
