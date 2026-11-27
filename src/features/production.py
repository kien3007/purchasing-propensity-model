"""
Production feature set and the extractor that produces it.

SELECTED_FEATURES were chosen by src/experiments/feature_selection.py from the full pool of
200 point-in-time features (27 core + 173 research, see FEATURE_GROUPS), in four stages:
  1. statistical filter on the train cutoffs: 1 near-constant and 44 near-duplicate features dropped (200 -> 155);
  2. LightGBM tree-gain ranking of the 155 (mean of 3 seeds);
  3. top-k curve on the validation cutoffs: top 100 is the best (val ROC-AUC 0.8424);
  4. permutation importance on validation: 13 features whose shuffling did not lower ROC-AUC dropped (-> 87,
     val ROC-AUC 0.8426 vs 0.8405 for the 27 core features).
Confirmed on the 7-fold rolling backtest on BOTH ranking and probability quality: ROC-AUC 0.8416 vs 0.8395
(better in 7/7 folds), Brier Skill Score 0.3473 vs 0.3365; the whole 200-feature pool gives 0.8415 / 0.3470
(docs/reports/experiments/feature_selection_backtest.md). The OOT test cutoffs were never used for the selection.
"""
from typing import Dict, List

import pandas as pd

from src.config.settings import time_config
from src.data.loader import DataLoader, build_household_category_days, build_household_department_days
from src.features.feature_builder import PointInTimeFeatureExtractor
from src.features.labels import FEATURE_LABELS_VI

SELECTED_FEATURES: List[str] = [
    # ranked by tree gain in the selection run (LightGBM on the filtered pool, mean of 3 seeds)
    "decayed_trips_hl30", "hist_hit_rate_8w", "personal_return_prob", "shopping_days_28d",
    "expected_days_to_next_trip", "share_gaps_within_h_180d", "std_gap_90d", "category_days_30d_grocery_dry",
    "classification_3", "mean_gap_90d", "max_gap_90d", "elapsed_vs_median_gap_90d",
    "median_gap_90d", "urgency_ratio", "days_since_last_perishable", "days_since_last_basket",
    "days_since_last_dairy_eggs", "shopping_days_180d", "hist_hit_rate_52w", "shopping_days_14d",
    "gap_iqr_180d", "classification_1", "elapsed_minus_mean_gap_180d", "active_week_share_lifetime",
    "spend_60d", "primary_store_mailer_items", "KID_CATEGORY_DESC", "discount_share_30d",
    "personal_return_prob_raw", "category_days_30d_dairy_eggs", "mean_trips_per_active_week_26w", "days_since_last_produce",
    "cv_inter_trip", "elapsed_vs_max_gap_180d", "share_gaps_within_h_life", "spend_ratio_7_vs_30",
    "classification_4", "last_basket_vs_avg_spend", "aov_ratio_30_vs_365", "spend_share_90d_produce",
    "spend_30d", "min_gap_90d", "hist_hit_rate_trend_8w_vs_52w", "spend_ratio_30_vs_180",
    "trips_ratio_60_vs_180", "days_since_last_meat_seafood", "std_inter_trip", "category_days_30d_bakery_deli",
    "current_active_week_streak", "n_categories_90d", "avg_distinct_items_90d", "spend_120d",
    "spend_7d", "perishable_basket_ratio_90d", "avg_departments_per_basket_90d", "trips_ratio_30_vs_365",
    "private_label_share_90d", "last_basket_spend", "last_basket_items", "max_gap_365d",
    "n_long_gaps_365d", "category_days_30d_frozen", "last_gap", "days_since_last_bakery_deli",
    "spend_trend_30_vs_90", "weekly_trips_slope_26w", "gap_trend_last3_vs_median", "baskets_count_7d",
    "primary_store_trip_share_365d", "days_since_last_drug_gm", "days_since_last_frozen", "cutoff_week_of_year",
    "std_trip_hour_90d", "std_trip_hour_365d", "median_basket_spend_180d", "category_days_30d_produce",
    "spend_share_90d_meat_seafood", "second_last_gap", "lifetime_spend", "spend_share_90d_frozen",
    "frequency_momentum_30_vs_90", "lifetime_spend_per_week", "classification_5", "spend_share_90d_dairy_eggs",
    "trips_ratio_7_vs_30", "days_since_last_other_store_trip", "new_store_trip_share_90d",
]


# Short Vietnamese labels (figures, reports, slides)
FEATURE_VI: Dict[str, str] = {f: FEATURE_LABELS_VI[f] for f in SELECTED_FEATURES}


def make_extractor(raw: Dict[str, pd.DataFrame], baskets: pd.DataFrame) -> PointInTimeFeatureExtractor:
    """Extractor that emits the full 200-feature pool (core + every research group, with side tables)."""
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
