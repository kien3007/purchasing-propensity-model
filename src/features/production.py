"""
Production feature set and the extractor that produces it.

SELECTED_FEATURES were chosen by src/experiments/feature_selection.py from the full pool of 200
point-in-time features (see ALL_GROUPS in src/features/feature_builder.py); every feature competed on
equal terms. Four stages, decided on the train and validation cutoffs only:
  1. statistical filter on the train cutoffs: 1 near-constant and 44 near-duplicate features dropped (200 -> 155);
  2. LightGBM tree-gain ranking of the 155 (mean of 3 seeds);
  3. top-k curve on validation: the curve is flat from about 50 features (0.8422-0.8424, seed noise 0.0001),
     so the smallest set within 0.0002 of the best is kept: top 50;
  4. permutation importance on validation: 5 features whose shuffling did not clearly lower ROC-AUC dropped (-> 45,
     val ROC-AUC 0.8423 vs 0.8424 for all 200).
7-fold rolling backtest vs all 200 features: ROC-AUC 0.8411 vs 0.8415 (95% CI contains 0 in every fold),
Brier Skill Score 0.343 vs 0.344 (docs/reports/experiments/feature_selection_backtest.md).
The OOT test cutoffs were never used for the selection.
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
    "expected_days_to_next_trip", "shopping_days_180d", "share_gaps_within_h_180d", "std_gap_90d",
    "category_days_30d_grocery_dry", "classification_3", "max_gap_90d", "mean_gap_90d",
    "elapsed_vs_median_gap_90d", "days_since_last_basket", "median_gap_90d", "urgency_ratio",
    "hist_hit_rate_52w", "days_since_last_dairy_eggs", "shopping_days_14d", "gap_iqr_180d",
    "classification_1", "spend_60d", "elapsed_minus_mean_gap_180d", "primary_store_mailer_items",
    "KID_CATEGORY_DESC", "cv_inter_trip", "category_days_30d_dairy_eggs", "mean_trips_per_active_week_26w",
    "gap_p90_life", "elapsed_vs_max_gap_180d", "spend_30d", "spend_ratio_7_vs_30",
    "days_since_last_produce", "last_basket_vs_avg_spend", "aov_ratio_30_vs_365", "classification_4",
    "spend_share_90d_produce", "share_gaps_within_h_life", "spend_120d", "hist_hit_rate_trend_8w_vs_52w",
    "personal_return_prob_raw", "days_ratio_14_vs_90", "weekly_trips_slope_12w", "trips_ratio_60_vs_180",
    "spend_ratio_30_vs_180",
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
