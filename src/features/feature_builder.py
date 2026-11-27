"""
Multi-Dimensional Point-in-Time Feature Engineering Module
Guarantees absolute absence of data leakage (strictly DAY <= t_0).
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging
import warnings

from src.config.settings import time_config
from src.data.loader import PRODUCT_CATEGORIES, day_to_week

logger = logging.getLogger(__name__)


# Research feature groups (EDA insights + temporal dynamics), used for ablation studies.
# The 27 features built first are listed in BASE_GROUPS below; they have no special status.
FEATURE_GROUPS: Dict[str, List[str]] = {
    "category_breadth": ["dept_breadth_90d", "avg_departments_per_basket_90d"],
    "gas_trips": ["gas_only_trip_ratio_90d", "non_gas_baskets_count_30d"],
    "regularity": ["cv_inter_trip"],
    "basket_mix": ["private_label_share_90d", "perishable_spend_ratio_90d"],
    "coupon_campaign": [
        "coupon_basket_ratio_90d", "days_since_last_coupon_redemption",
        "campaigns_received_180d", "active_campaign_count", "days_until_active_campaign_end",
    ],
    "causal_store": ["primary_store_display_items", "primary_store_mailer_items"],
    # --- Temporal-dynamics research groups (round 2) ---
    "personal_survival": ["personal_return_prob", "n_observed_gaps"],
    "hit_rate_history": ["hist_hit_rate_24w", "hist_hit_rate_8w"],
    "activity_consistency": ["active_weeks_12w", "shopping_days_28d", "max_gap_90d", "last_gap"],
    "tenure": ["days_since_first_purchase", "lifetime_trips_per_week"],
    "spend_trend": ["spend_trend_30_vs_90", "discount_share_90d"],
    "calendar": ["holiday_days_in_window"],
    # --- Round 3: wider candidate pool (category, gaps, windows, basket, time, store, campaign history) ---
    "category_recency": [f"days_since_last_{c}" for c in PRODUCT_CATEGORIES],
    "category_spend_share": [f"spend_share_90d_{c}" for c in PRODUCT_CATEGORIES],
    "gap_dynamics": ["min_gap_90d", "mean_gap_180d", "gap_trend_last3_vs_median", "second_last_gap",
                     "gap_iqr_180d", "elapsed_vs_max_gap_180d"],
    "multi_window_trends": ["baskets_count_7d", "spend_7d", "spend_14d", "spend_60d",
                            "trips_ratio_14_vs_90", "trips_ratio_60_vs_180", "spend_ratio_30_vs_180"],
    "basket_structure": ["avg_distinct_items_90d", "avg_basket_spend_30d", "max_basket_spend_90d",
                         "std_basket_spend_90d", "median_basket_spend_180d", "small_basket_ratio_90d",
                         "coupon_discount_share_90d", "spend_per_item_90d"],
    "shopping_time": ["avg_trip_hour_90d", "std_trip_hour_90d", "morning_trip_share_90d", "evening_trip_share_90d"],
    "store_network": ["n_stores_90d", "n_stores_180d", "primary_store_trip_share_90d",
                      "days_since_last_primary_store_trip"],
    "campaign_history": ["campaigns_received_total", "type_a_campaigns_received_total",
                         "days_since_last_campaign_start", "days_since_last_campaign_end",
                         "coupons_redeemed_lifetime"],
    # --- Round 4: second expansion of the pool (to 200 candidates) ---
    "window_frequency": ["shopping_days_7d", "shopping_days_14d", "shopping_days_60d", "shopping_days_90d",
                         "shopping_days_180d", "shopping_days_365d", "baskets_count_120d", "baskets_count_365d",
                         "spend_120d", "spend_365d"],
    "weekly_activity": ["active_weeks_4w", "active_weeks_8w", "active_weeks_26w", "active_weeks_52w",
                        "current_active_week_streak", "longest_inactive_week_streak_26w",
                        "mean_trips_per_active_week_26w"],
    "hit_rate_more": ["hist_hit_rate_4w", "hist_hit_rate_12w", "hist_hit_rate_52w", "hist_hit_rate_trend_8w_vs_52w"],
    "decayed_activity": ["decayed_trips_hl7", "decayed_trips_hl14", "decayed_trips_hl30", "decayed_spend_hl30"],
    "trend_slopes": ["weekly_trips_slope_12w", "weekly_trips_slope_26w", "weekly_spend_slope_12w"],
    "window_ratios": ["trips_ratio_7_vs_30", "trips_ratio_30_vs_365", "days_ratio_14_vs_90", "spend_ratio_7_vs_30",
                      "spend_ratio_90_vs_365", "aov_ratio_30_vs_365"],
    "gap_distribution": ["gap_p75_life", "gap_p90_life", "mean_gap_90d", "std_gap_90d", "median_gap_90d",
                         "median_gap_365d", "max_gap_365d", "gap_skew_life", "n_long_gaps_365d",
                         "share_gaps_within_h_life", "share_gaps_within_h_180d"],
    "elapsed_vs_cycle": ["elapsed_vs_median_gap_90d", "elapsed_vs_p90_gap_life", "elapsed_minus_mean_gap_180d",
                         "personal_return_prob_raw", "expected_days_to_next_trip", "elapsed_gap_percentile_life"],
    "weekday_pattern": ["dow_entropy_180d", "top_dow_share_180d"],
    "basket_more": ["aov_365d", "avg_items_per_basket_30d", "avg_items_per_basket_365d", "std_basket_items_90d",
                    "large_basket_ratio_90d", "last_basket_spend", "last_basket_items", "last_basket_vs_avg_spend"],
    "category_activity": [f"category_days_30d_{c}" for c in PRODUCT_CATEGORIES if c != "gas"]
                         + ["n_categories_30d", "n_categories_90d"],
    "dept_breadth_more": ["dept_breadth_30d", "dept_breadth_365d", "new_depts_90d"],
    "price_promo": ["discount_share_30d", "discount_share_365d", "coupon_basket_ratio_365d",
                    "private_label_share_365d", "perishable_spend_ratio_30d", "gas_only_trips_90d",
                    "days_since_last_gas_trip", "redemptions_365d"],
    "campaign_more": ["type_b_campaigns_received_total", "type_c_campaigns_received_total", "active_type_a",
                      "active_type_b", "active_type_c", "campaign_days_covered_90d"],
    "store_more": ["n_stores_30d", "primary_store_trip_share_365d", "days_since_last_other_store_trip",
                   "new_store_trip_share_90d"],
    "time_more": ["avg_trip_hour_365d", "std_trip_hour_365d"],
    "tenure_more": ["lifetime_spend", "lifetime_spend_per_week", "active_week_share_lifetime"],
}

# The 27 features built first (always emitted, no side tables needed), grouped like every other group.
# They have no special status: feature selection and the ablation treat all groups alike.
BASE_GROUPS: Dict[str, List[str]] = {
    "base_recency_cycle": ["days_since_last_basket", "days_since_last_perishable", "median_inter_trip",
                           "std_inter_trip", "urgency_ratio"],
    "base_frequency": ["baskets_count_14d", "baskets_count_30d", "baskets_count_60d", "baskets_count_90d",
                       "baskets_count_180d", "frequency_momentum_30_vs_90"],
    "base_spend_basket": ["spend_30d", "spend_90d", "spend_180d", "aov_90d", "avg_items_per_basket_90d",
                          "perishable_basket_ratio_90d"],
    "base_marketing": ["is_targeted_by_active_campaign", "coupon_redemption_count_180d"],
    "base_store": ["store_loyalty_index"],
    "demographics": ["classification_1", "classification_2", "classification_3", "HOMEOWNER_DESC",
                     "classification_4", "classification_5", "KID_CATEGORY_DESC"],
}
ALL_GROUPS: Dict[str, List[str]] = {**BASE_GROUPS, **FEATURE_GROUPS}


def group_of(feature: str) -> str:
    return next((g for g, cols in ALL_GROUPS.items() if feature in cols), "other")

# Weeks with holiday spikes found in the EDA (Thanksgiving & Christmas/New Year, both years)
HOLIDAY_WEEKS = {47, 51, 52, 99, 103, 104}


class PointInTimeFeatureExtractor:
    """
    Extracts behavioral, monetary, cycle, marketing, store loyalty,
    and demographic features for each household as of an arbitrary cutoff date t_0.
    """
    def __init__(
        self,
        baskets_df: pd.DataFrame,
        campaigns_df: Optional[pd.DataFrame] = None,
        redemptions_df: Optional[pd.DataFrame] = None,
        demographics_df: Optional[pd.DataFrame] = None,
        lookback_days: int = time_config.observation_window_days,
        household_dept_days_df: Optional[pd.DataFrame] = None,
        causal_store_week_df: Optional[pd.DataFrame] = None,
        extended_features: bool = False,
        household_category_days_df: Optional[pd.DataFrame] = None,
    ):
        """
        extended_features: also emit the research groups in FEATURE_GROUPS.
            Off by default: the feature ablation (src/pipelines/feature_ablation.py,
            report in docs/reports/feature_ablation.md) found no gain over the
            core features, whose frequency/recency signals already carry this
            information.
        """
        self.extended_features = extended_features
        self.baskets = baskets_df
        self.campaigns = campaigns_df
        self.redemptions = redemptions_df
        self.demographics = demographics_df
        self.hh_dept_days = household_dept_days_df
        self.causal_store_week = causal_store_week_df
        self.hh_cat_days = household_category_days_df
        self.lookback_days = lookback_days
        self.all_households = pd.DataFrame({"household_key": list(range(1, 2501))})

    def extract_features_for_cutoff(self, t0: int) -> pd.DataFrame:
        """Extract all features for a single cutoff date t_0."""
        # 1. Slice strictly historical data: the `lookback_days` days ending at t0,
        #    i.e. t0 - lookback_days < DAY <= t0. Every "N-day" window below uses the
        #    same convention (DAY > t0 - N), so a "30d" window spans exactly 30 days.
        hist = self.baskets[(self.baskets["DAY"] <= t0) & (self.baskets["DAY"] > t0 - self.lookback_days)].copy()
        
        # Base dataframe with all 2,500 households
        feats = self.all_households.copy()
        feats["cutoff_day"] = t0

        # --- A. Recency & Timing Dynamics ---
        # Latest trip date up to t0
        latest_trip = hist.groupby("household_key")["DAY"].max().reset_index()
        latest_trip.rename(columns={"DAY": "last_trip_day"}, inplace=True)
        feats = feats.merge(latest_trip, on="household_key", how="left")
        feats["days_since_last_basket"] = (t0 - feats["last_trip_day"]).fillna(self.lookback_days + 1)

        # Latest perishable purchase
        perish_hist = hist[hist["has_perishable"] == True]
        if not perish_hist.empty:
            latest_perish = perish_hist.groupby("household_key")["DAY"].max().reset_index()
            latest_perish.rename(columns={"DAY": "last_perish_day"}, inplace=True)
            feats = feats.merge(latest_perish, on="household_key", how="left")
            feats["days_since_last_perishable"] = (t0 - feats["last_perish_day"]).fillna(self.lookback_days + 1)
        else:
            feats["days_since_last_perishable"] = self.lookback_days + 1

        # Inter-trip cycle statistics, measured between DISTINCT shopping days
        # (same-day repeat baskets would otherwise count as 0-day cycles).
        gap_col = "inter_shopping_day_gap" if "inter_shopping_day_gap" in hist.columns else "inter_trip_days"
        inter_stats = hist.groupby("household_key")[gap_col].agg(["median", "std"]).reset_index()
        inter_stats.columns = ["household_key", "median_inter_trip", "std_inter_trip"]
        feats = feats.merge(inter_stats, on="household_key", how="left")
        known_cadence = feats["median_inter_trip"].notna()
        feats["median_inter_trip"] = feats["median_inter_trip"].fillna(self.lookback_days)
        feats["std_inter_trip"] = feats["std_inter_trip"].fillna(0)

        # Critical Feature: Urgency Ratio (Personalized Lateness).
        # Households without an observed cycle (< 2 shopping days in the window) are
        # measured against the population's median cycle at t0, so a household with
        # no recent trips reads as overdue instead of "on rhythm" (urgency ~ 1.0).
        population_cadence = hist[gap_col].median()
        if pd.isna(population_cadence) or population_cadence <= 0:
            population_cadence = 1.0
        cadence = feats["median_inter_trip"].where(known_cadence, population_cadence).clip(lower=1.0)
        feats["urgency_ratio"] = feats["days_since_last_basket"] / cadence

        # --- B. Frequency & Momentum ---
        for window in [14, 30, 60, 90, 180]:
            sub = hist[hist["DAY"] > t0 - window]
            counts = sub.groupby("household_key")["BASKET_ID"].nunique().reset_index()
            counts.columns = ["household_key", f"baskets_count_{window}d"]
            feats = feats.merge(counts, on="household_key", how="left")
            feats[f"baskets_count_{window}d"] = feats[f"baskets_count_{window}d"].fillna(0)

        # Frequency Momentum (Short-term velocity vs Baseline)
        feats["frequency_momentum_30_vs_90"] = (
            (feats["baskets_count_30d"] / 30.0) / 
            ((feats["baskets_count_90d"] / 90.0) + 1e-5)
        )

        # --- C. Monetary & Basket Architecture ---
        for window in [30, 90, 180]:
            sub = hist[hist["DAY"] > t0 - window]
            spend = sub.groupby("household_key")["basket_spend"].sum().reset_index()
            spend.columns = ["household_key", f"spend_{window}d"]
            feats = feats.merge(spend, on="household_key", how="left")
            feats[f"spend_{window}d"] = feats[f"spend_{window}d"].fillna(0)

        feats["aov_90d"] = feats["spend_90d"] / (feats["baskets_count_90d"] + 1e-5)

        # Average items and department breadth in 90 days
        sub90 = hist[hist["DAY"] > t0 - 90]
        if not sub90.empty:
            avg_items = sub90.groupby("household_key")["basket_items"].mean().reset_index()
            avg_items.columns = ["household_key", "avg_items_per_basket_90d"]
            feats = feats.merge(avg_items, on="household_key", how="left")
            feats["avg_items_per_basket_90d"] = feats["avg_items_per_basket_90d"].fillna(0)

            # Perishable basket proportion
            perish_ratio = sub90.groupby("household_key")["has_perishable"].mean().reset_index()
            perish_ratio.columns = ["household_key", "perishable_basket_ratio_90d"]
            feats = feats.merge(perish_ratio, on="household_key", how="left")
            feats["perishable_basket_ratio_90d"] = feats["perishable_basket_ratio_90d"].fillna(0)
        else:
            feats["avg_items_per_basket_90d"] = 0
            feats["perishable_basket_ratio_90d"] = 0

        # --- D. Marketing & Coupon Responsiveness ---
        if self.campaigns is not None and not self.campaigns.empty:
            # Active campaigns at t0
            active_camps = self.campaigns[
                (self.campaigns["START_DAY"] <= t0) & (self.campaigns["END_DAY"] >= t0)
            ]
            active_hh = set(active_camps["household_key"].unique())
            feats["is_targeted_by_active_campaign"] = feats["household_key"].isin(active_hh).astype(int)
        else:
            feats["is_targeted_by_active_campaign"] = 0

        if self.redemptions is not None and not self.redemptions.empty:
            # Historical coupon redemptions up to t0
            hist_red = self.redemptions[
                (self.redemptions["DAY"] <= t0) & (self.redemptions["DAY"] > t0 - 180)  # fixed 180d, as named
            ]
            red_counts = hist_red.groupby("household_key")["COUPON_UPC"].count().reset_index()
            red_counts.columns = ["household_key", "coupon_redemption_count_180d"]
            feats = feats.merge(red_counts, on="household_key", how="left")
            feats["coupon_redemption_count_180d"] = feats["coupon_redemption_count_180d"].fillna(0)
        else:
            feats["coupon_redemption_count_180d"] = 0

        # --- E. Store Loyalty ---
        if not hist.empty:
            store_agg = hist.groupby(["household_key", "STORE_ID"])["basket_spend"].sum().reset_index()
            primary_store = store_agg.sort_values(["household_key", "basket_spend"], ascending=[True, False]).groupby("household_key").first().reset_index()
            primary_store.rename(columns={"STORE_ID": "primary_store_id", "basket_spend": "primary_store_spend"}, inplace=True)
            
            feats = feats.merge(primary_store[["household_key", "primary_store_id", "primary_store_spend"]], on="household_key", how="left")
            # share of the household's spend (over the whole history window) at its primary store
            hist_spend = hist.groupby("household_key")["basket_spend"].sum()
            feats["store_loyalty_index"] = (
                feats["primary_store_spend"] / (feats["household_key"].map(hist_spend) + 1e-5)
            ).fillna(0).clip(0, 1)
            # primary_store_id is used internally (causal display/mailer lookup) but is
            # NOT emitted as a model feature: a store ID has no numeric order, and on
            # validation dropping it was neutral (ROC-AUC 0.8697 vs 0.8697) while a
            # 228-level categorical overfit (0.8672). See README section 4 (So sánh công bằng).
            feats["primary_store_id"] = feats["primary_store_id"].fillna(0).astype("float64")
        else:
            feats["primary_store_id"] = 0
            feats["store_loyalty_index"] = 0

        # --- G. EDA-driven extended features (opt-in, see FEATURE_GROUPS) ---
        if self.extended_features:
            with warnings.catch_warnings():  # ~170 column inserts; the frame is consolidated right after
                warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
                feats = self._add_extended_features(feats, hist, t0)
            feats = feats.copy()

        # --- F. Demographics ---
        if self.demographics is not None:
            demo_cols = [
                "household_key", "classification_1", "classification_2", "classification_3",
                "HOMEOWNER_DESC", "classification_4", "classification_5", "KID_CATEGORY_DESC"
            ]
            avail_cols = [c for c in demo_cols if c in self.demographics.columns]
            feats = feats.merge(self.demographics[avail_cols], on="household_key", how="left")
            # Fill missing with UNKNOWN
            for c in avail_cols:
                if c != "household_key":
                    feats[c] = feats[c].fillna("UNKNOWN").astype("category")

        # Cleanup intermediate helper columns
        drop_cols = ["last_trip_day", "last_perish_day", "primary_store_spend", "primary_store_id"]
        feats.drop(columns=[c for c in drop_cols if c in feats.columns], inplace=True)

        return feats

    def _add_extended_features(self, feats: pd.DataFrame, hist: pd.DataFrame, t0: int) -> pd.DataFrame:
        """
        Features motivated by EDA findings. All inputs are restricted to DAY <= t0.
        Columns missing from the basket table (e.g. synthetic test fixtures) are
        handled by emitting neutral defaults.
        """
        def merge_metric(df, series, name, fill):
            out = df.merge(series.rename(name).reset_index(), on="household_key", how="left")
            if fill is not None:
                out[name] = out[name].fillna(fill)
            return out

        sub90 = hist[hist["DAY"] > t0 - 90]
        g90 = sub90.groupby("household_key")

        # 1. Category breadth (EDA, within the 6-15 baskets tier: 65.4% -> 84.3% as breadth grows)
        if self.hh_dept_days is not None:
            hd = self.hh_dept_days
            hd = hd[(hd["DAY"] <= t0) & (hd["DAY"] > t0 - 90)]
            feats = merge_metric(feats, hd.groupby("household_key")["DEPARTMENT"].nunique(), "dept_breadth_90d", 0)
        else:
            feats["dept_breadth_90d"] = 0
        if "n_departments" in sub90.columns:
            feats = merge_metric(feats, g90["n_departments"].mean(), "avg_departments_per_basket_90d", 0)
        else:
            feats["avg_departments_per_basket_90d"] = 0

        # 2. Gas-only trips (EDA: 95.8% of gas baskets contain nothing else)
        if "is_gas_only" in hist.columns:
            feats = merge_metric(feats, g90["is_gas_only"].mean(), "gas_only_trip_ratio_90d", 0)
            sub30 = hist[(hist["DAY"] > t0 - 30) & (~hist["is_gas_only"].astype(bool))]
            feats = merge_metric(feats, sub30.groupby("household_key")["BASKET_ID"].nunique(), "non_gas_baskets_count_30d", 0)
        else:
            feats["gas_only_trip_ratio_90d"] = 0
            feats["non_gas_baskets_count_30d"] = feats["baskets_count_30d"]

        # 3. Regularity: coefficient of variation of inter-trip gaps
        #    (EDA at day 630: CV <= 0.65 -> 84.0% return vs CV > 0.85 -> 65.4%).
        #    Left NaN when fewer than 2 gaps exist (undefined); models impute/handle NaN.
        #    Gaps between distinct shopping days, as in the EDA (SELECT DISTINCT household_key, DAY).
        gap_col = "inter_shopping_day_gap" if "inter_shopping_day_gap" in hist.columns else "inter_trip_days"
        gaps = hist.groupby("household_key")[gap_col]
        cv = gaps.std() / gaps.mean().replace(0, np.nan)
        cv[gaps.count() < 2] = np.nan
        feats = merge_metric(feats, cv, "cv_inter_trip", None)

        # 4. Basket mix: private-label and perishable spend share (90d)
        if {"private_spend", "perishable_spend"}.issubset(sub90.columns):
            spend90 = g90["basket_spend"].sum().replace(0, np.nan)
            feats = merge_metric(feats, g90["private_spend"].sum() / spend90, "private_label_share_90d", 0)
            feats = merge_metric(feats, g90["perishable_spend"].sum() / spend90, "perishable_spend_ratio_90d", 0)
        else:
            feats["private_label_share_90d"] = 0
            feats["perishable_spend_ratio_90d"] = 0

        # 5. Coupon & campaign exposure
        if "used_coupon" in sub90.columns:
            feats = merge_metric(feats, g90["used_coupon"].mean(), "coupon_basket_ratio_90d", 0)
        else:
            feats["coupon_basket_ratio_90d"] = 0

        if self.redemptions is not None and not self.redemptions.empty:
            red = self.redemptions[self.redemptions["DAY"] <= t0]
            last_red = t0 - red.groupby("household_key")["DAY"].max()
            feats = merge_metric(feats, last_red, "days_since_last_coupon_redemption", self.lookback_days + 1)
        else:
            feats["days_since_last_coupon_redemption"] = self.lookback_days + 1

        if self.campaigns is not None and not self.campaigns.empty:
            camp = self.campaigns
            received = camp[(camp["START_DAY"] <= t0) & (camp["START_DAY"] > t0 - 180)]  # fixed 180d, as named
            feats = merge_metric(feats, received.groupby("household_key")["CAMPAIGN"].nunique(), "campaigns_received_180d", 0)
            active = camp[(camp["START_DAY"] <= t0) & (camp["END_DAY"] >= t0)]
            feats = merge_metric(feats, active.groupby("household_key")["CAMPAIGN"].nunique(), "active_campaign_count", 0)
            feats = merge_metric(feats, active.groupby("household_key")["END_DAY"].max() - t0, "days_until_active_campaign_end", 0)
        else:
            feats["campaigns_received_180d"] = 0
            feats["active_campaign_count"] = 0
            feats["days_until_active_campaign_end"] = 0

        # 6. In-store display / mailer intensity at the household's primary store,
        #    for the week that contains t0 (known to the retailer at t0).
        if self.causal_store_week is not None and "primary_store_id" in feats.columns:
            wk = self.causal_store_week[self.causal_store_week["WEEK_NO"] == day_to_week(t0)]
            wk = wk.set_index("STORE_ID")
            store = feats["primary_store_id"]
            feats["primary_store_display_items"] = store.map(wk["display_items"]).fillna(0).astype("float64").values
            feats["primary_store_mailer_items"] = store.map(wk["mailer_items"]).fillna(0).astype("float64").values
        else:
            feats["primary_store_display_items"] = 0
            feats["primary_store_mailer_items"] = 0

        feats = self._add_temporal_dynamics_features(feats, hist, t0)
        feats = self._add_round3_features(feats, hist, t0)
        feats = self._add_round4_features(feats, hist, t0)
        return feats

    def _add_temporal_dynamics_features(self, feats: pd.DataFrame, hist: pd.DataFrame, t0: int) -> pd.DataFrame:
        """
        Round-2 research features built on the timing of shopping DAYS (DAY <= t0 only).
        """
        horizon = time_config.prediction_window_days
        hh = feats["household_key"]
        days = hist.drop_duplicates(["household_key", "DAY"])[["household_key", "DAY"]]
        gap_col = "inter_shopping_day_gap" if "inter_shopping_day_gap" in hist.columns else "inter_trip_days"
        gaps = hist.loc[hist[gap_col].notna(), ["household_key", gap_col]].rename(columns={gap_col: "gap"})
        elapsed = feats.set_index("household_key")["days_since_last_basket"]

        # 1. Personal survival: P(next trip within `horizon` days | already `e` days since last trip),
        #    estimated from the household's own completed gaps, shrunk toward the population
        #    estimate with weight `a` (empirical-Bayes style smoothing).
        a = 2.0
        pop = np.sort(gaps["gap"].to_numpy())

        def pop_prob(e: np.ndarray) -> np.ndarray:
            at_risk = len(pop) - np.searchsorted(pop, e, side="right")              # gaps > e
            hit = np.searchsorted(pop, e + horizon, side="right") - np.searchsorted(pop, e, side="right")
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(at_risk > 0, hit / np.maximum(at_risk, 1), 0.0)

        g = gaps.merge(elapsed.rename("e").reset_index(), on="household_key", how="left")
        g["at_risk"] = g["gap"] > g["e"]
        g["hit"] = g["at_risk"] & (g["gap"] <= g["e"] + horizon)
        agg = g.groupby("household_key").agg(n_gaps=("gap", "size"), at_risk=("at_risk", "sum"), hit=("hit", "sum"))
        agg = agg.reindex(hh).fillna(0)
        prior = pop_prob(elapsed.reindex(hh).to_numpy())
        feats["personal_return_prob"] = ((agg["hit"] + a * prior) / (agg["at_risk"] + a)).to_numpy()
        feats["n_observed_gaps"] = agg["n_gaps"].to_numpy()

        # 2. Historical hit rate: share of past label-length windows (all fully observed before t0)
        #    in which the household shopped -- the label itself, measured in the past.
        anchors = [t0 - horizon - 7 * k for k in range(24)]
        anchors = [d for d in anchors if d - (t0 - self.lookback_days) >= 0]
        day_arr = days["DAY"].to_numpy()
        hits = {}
        for d in anchors:
            in_win = (day_arr > d) & (day_arr <= d + horizon)
            hits[d] = days.loc[in_win, "household_key"].unique()
        hit_df = pd.DataFrame({d: hh.isin(hits[d]).to_numpy() for d in anchors})
        feats["hist_hit_rate_24w"] = hit_df.mean(axis=1).to_numpy() if anchors else np.nan
        recent = anchors[:8]
        feats["hist_hit_rate_8w"] = hit_df[recent].mean(axis=1).to_numpy() if recent else np.nan

        # 3. Activity consistency
        last84 = hist[hist["DAY"] > t0 - 84]
        wk = (last84["DAY"] - (t0 - 84) - 1) // 7
        feats["active_weeks_12w"] = (
            pd.Series(wk.to_numpy()).groupby(last84["household_key"].to_numpy()).nunique().reindex(hh).fillna(0).to_numpy() / 12.0
        )
        feats["shopping_days_28d"] = (
            days[days["DAY"] > t0 - 28].groupby("household_key")["DAY"].nunique().reindex(hh).fillna(0).to_numpy()
        )
        recent_gaps = hist.loc[(hist[gap_col].notna()) & (hist["DAY"] > t0 - 90), ["household_key", gap_col]]
        max_gap = recent_gaps.groupby("household_key")[gap_col].max().reindex(hh)
        # include the currently open (censored) gap: a long current absence is the longest gap
        feats["max_gap_90d"] = np.fmax(max_gap.to_numpy(), elapsed.reindex(hh).to_numpy())
        last_gap = hist.loc[hist[gap_col].notna()].sort_values("DAY").groupby("household_key")[gap_col].last()
        feats["last_gap"] = last_gap.reindex(hh).to_numpy()

        # 4. Tenure (full history up to t0, not just the lookback window)
        full = self.baskets[self.baskets["DAY"] <= t0]
        first_day = full.groupby("household_key")["DAY"].min().reindex(hh)
        n_trips = full.groupby("household_key")["BASKET_ID"].nunique().reindex(hh)
        tenure = (t0 - first_day + 1).to_numpy()
        feats["days_since_first_purchase"] = np.nan_to_num(tenure, nan=0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            feats["lifetime_trips_per_week"] = np.nan_to_num(n_trips.to_numpy() / tenure * 7.0, nan=0.0)

        # 5. Spend trend & discount sensitivity
        feats["spend_trend_30_vs_90"] = (feats["spend_30d"] / 30.0) / (feats["spend_90d"] / 90.0 + 1e-5)
        if "retail_discount" in hist.columns:
            s90 = hist[hist["DAY"] > t0 - 90].groupby("household_key")
            disc = (-s90["retail_discount"].sum()) / s90["basket_spend"].sum().replace(0, np.nan)
            feats["discount_share_90d"] = disc.reindex(hh).fillna(0).to_numpy()
        else:
            feats["discount_share_90d"] = 0.0

        # 6. Calendar: holiday-week days inside the prediction window (calendar known in advance)
        window_days = np.arange(t0 + 1, t0 + horizon + 1)
        feats["holiday_days_in_window"] = int(sum(day_to_week(d) in HOLIDAY_WEEKS for d in window_days))

        return feats

    def _add_round3_features(self, feats: pd.DataFrame, hist: pd.DataFrame, t0: int) -> pd.DataFrame:
        """
        Round-3 candidate features (wider pool for feature selection). Inputs restricted to DAY <= t0;
        the lookback window (t0 - lookback, t0] unless stated otherwise. Missing source columns
        (synthetic test fixtures) give neutral defaults.
        """
        hh = feats["household_key"]
        L = self.lookback_days
        nan = np.nan

        def col(series, fill=nan):
            return series.reindex(hh).fillna(fill).to_numpy() if fill is not None else series.reindex(hh).to_numpy()

        def window(days):
            return hist[hist["DAY"] > t0 - days]

        # 1-2. Per-category recency and 90-day spend share
        if self.hh_cat_days is not None:
            cd = self.hh_cat_days
            cd = cd[(cd["DAY"] <= t0) & (cd["DAY"] > t0 - L)]
            last = cd.groupby(["household_key", "category"])["DAY"].max().unstack()
            cd90 = cd[cd["DAY"] > t0 - 90]
            spend90 = cd90.groupby(["household_key", "category"])["spend"].sum().unstack()
            total90 = feats.set_index("household_key")["spend_90d"].replace(0, nan)
            for c in PRODUCT_CATEGORIES:
                last_c = last[c] if c in last.columns else pd.Series(dtype=float)
                feats[f"days_since_last_{c}"] = col(t0 - last_c, L + 1)
                sp = spend90[c] if c in spend90.columns else pd.Series(dtype=float)
                feats[f"spend_share_90d_{c}"] = np.nan_to_num(col(sp, 0) / total90.reindex(hh).to_numpy(), nan=0.0)
        else:
            for c in PRODUCT_CATEGORIES:
                feats[f"days_since_last_{c}"] = L + 1
                feats[f"spend_share_90d_{c}"] = 0.0

        # 3. Gap dynamics (gaps between distinct shopping days, gap stored on the later day)
        gap_col = "inter_shopping_day_gap" if "inter_shopping_day_gap" in hist.columns else "inter_trip_days"
        gp = hist.loc[hist[gap_col].notna(), ["household_key", "DAY", gap_col]].rename(columns={gap_col: "gap"})
        gp = gp.sort_values(["household_key", "DAY"])
        g_all = gp.groupby("household_key")["gap"]
        g180 = gp[gp["DAY"] > t0 - 180].groupby("household_key")["gap"]   # "_180d" features: last 180 days only
        feats["min_gap_90d"] = col(gp[gp["DAY"] > t0 - 90].groupby("household_key")["gap"].min(), None)
        feats["mean_gap_180d"] = col(g180.mean(), None)
        last3 = gp.groupby("household_key").tail(3).groupby("household_key")["gap"].mean()
        with np.errstate(divide="ignore", invalid="ignore"):
            feats["gap_trend_last3_vs_median"] = col(last3 / g_all.median().replace(0, nan), None)
        second_last = gp.groupby("household_key").nth(-2)  # rows; households with < 2 gaps are absent
        feats["second_last_gap"] = col(second_last.set_index("household_key")["gap"], None)
        feats["gap_iqr_180d"] = col(g180.quantile(0.75) - g180.quantile(0.25), None)
        elapsed = feats["days_since_last_basket"].to_numpy()
        with np.errstate(divide="ignore", invalid="ignore"):
            feats["elapsed_vs_max_gap_180d"] = elapsed / col(g180.max().replace(0, nan), None)

        # 4. Multi-window counts, spend and ratios
        for days in [7]:
            feats[f"baskets_count_{days}d"] = col(window(days).groupby("household_key")["BASKET_ID"].nunique(), 0)
        for days in [7, 14, 60]:
            feats[f"spend_{days}d"] = col(window(days).groupby("household_key")["basket_spend"].sum(), 0)
        eps = 1e-5
        feats["trips_ratio_14_vs_90"] = (feats["baskets_count_14d"] / 14) / (feats["baskets_count_90d"] / 90 + eps)
        feats["trips_ratio_60_vs_180"] = (feats["baskets_count_60d"] / 60) / (feats["baskets_count_180d"] / 180 + eps)
        feats["spend_ratio_30_vs_180"] = (feats["spend_30d"] / 30) / (feats["spend_180d"] / 180 + eps)

        # 5. Basket structure
        w90, w30 = window(90), window(30)
        g90 = w90.groupby("household_key")
        feats["avg_distinct_items_90d"] = (col(g90["distinct_items"].mean(), 0) if "distinct_items" in hist.columns
                                           else 0.0)
        feats["avg_basket_spend_30d"] = col(w30.groupby("household_key")["basket_spend"].mean(), 0)
        feats["max_basket_spend_90d"] = col(g90["basket_spend"].max(), 0)
        feats["std_basket_spend_90d"] = col(g90["basket_spend"].std(), 0)
        feats["median_basket_spend_180d"] = col(window(180).groupby("household_key")["basket_spend"].median(), 0)
        feats["small_basket_ratio_90d"] = col((w90["basket_spend"] < 10).groupby(w90["household_key"]).mean(), 0)
        spend_sum = g90["basket_spend"].sum().replace(0, nan)
        if "coupon_discount" in hist.columns:
            feats["coupon_discount_share_90d"] = col(-g90["coupon_discount"].sum() / spend_sum, 0)
        else:
            feats["coupon_discount_share_90d"] = 0.0
        feats["spend_per_item_90d"] = col(spend_sum / g90["basket_items"].sum().replace(0, nan), 0)

        # 6. Time of day (TRANS_TIME is HHMM)
        if "trans_time" in hist.columns:
            hour = (w90["trans_time"].astype(float) // 100).groupby(w90["household_key"])
            feats["avg_trip_hour_90d"] = col(hour.mean(), None)
            feats["std_trip_hour_90d"] = col(hour.std(), None)
            feats["morning_trip_share_90d"] = col(hour.apply(lambda h: (h < 12).mean()), None)
            feats["evening_trip_share_90d"] = col(hour.apply(lambda h: (h >= 18).mean()), None)
        else:
            for c in ["avg_trip_hour_90d", "std_trip_hour_90d", "morning_trip_share_90d", "evening_trip_share_90d"]:
                feats[c] = nan

        # 7. Store network
        feats["n_stores_90d"] = col(g90["STORE_ID"].nunique(), 0)
        feats["n_stores_180d"] = col(window(180).groupby("household_key")["STORE_ID"].nunique(), 0)
        trips_store = w90.groupby(["household_key", "STORE_ID"])["BASKET_ID"].nunique()
        top_share = trips_store.groupby("household_key").max() / trips_store.groupby("household_key").sum()
        feats["primary_store_trip_share_90d"] = col(top_share, 0)
        if "primary_store_id" in feats.columns:
            ps = feats.set_index("household_key")["primary_store_id"]
            at_ps = hist[hist["STORE_ID"].astype("float64").to_numpy() == hist["household_key"].map(ps).to_numpy()]
            feats["days_since_last_primary_store_trip"] = col(t0 - at_ps.groupby("household_key")["DAY"].max(), L + 1)
        else:
            feats["days_since_last_primary_store_trip"] = L + 1

        # 8. Campaign & coupon history (campaign schedules are known in advance; full history up to t0)
        if self.campaigns is not None and not self.campaigns.empty:
            camp = self.campaigns[self.campaigns["START_DAY"] <= t0]
            desc_col = next((c for c in camp.columns if c.startswith("DESCRIPTION")), None)
            feats["campaigns_received_total"] = col(camp.groupby("household_key")["CAMPAIGN"].nunique(), 0)
            if desc_col is not None:
                ta = camp[camp[desc_col] == "TypeA"]
                feats["type_a_campaigns_received_total"] = col(ta.groupby("household_key")["CAMPAIGN"].nunique(), 0)
            else:
                feats["type_a_campaigns_received_total"] = 0
            feats["days_since_last_campaign_start"] = col(t0 - camp.groupby("household_key")["START_DAY"].max(), None)
            ended = camp[camp["END_DAY"] < t0]
            feats["days_since_last_campaign_end"] = col(t0 - ended.groupby("household_key")["END_DAY"].max(), None)
        else:
            for c in ["campaigns_received_total", "type_a_campaigns_received_total"]:
                feats[c] = 0
            feats["days_since_last_campaign_start"] = nan
            feats["days_since_last_campaign_end"] = nan
        if self.redemptions is not None and not self.redemptions.empty:
            red = self.redemptions[self.redemptions["DAY"] <= t0]
            feats["coupons_redeemed_lifetime"] = col(red.groupby("household_key")["COUPON_UPC"].count(), 0)
        else:
            feats["coupons_redeemed_lifetime"] = 0

        return feats

    def _add_round4_features(self, feats: pd.DataFrame, hist: pd.DataFrame, t0: int) -> pd.DataFrame:
        """
        Round-4 candidate features (second pool expansion, 96 features). Inputs restricted to DAY <= t0.
        "_life" = the whole lookback window (full history by default). Households are 1..N in order.
        """
        H = time_config.prediction_window_days
        L = self.lookback_days
        nan = np.nan
        eps = 1e-5
        hh = feats["household_key"]
        n = len(hh)
        idx_of = pd.Series(np.arange(n), index=hh.to_numpy())

        def col(series, fill=nan):
            s = series.reindex(hh)
            return s.fillna(fill).to_numpy() if fill is not None else s.to_numpy()

        def window(days):
            return hist[hist["DAY"] > t0 - days]

        def safe_div(a, b):
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(b > 0, a / np.where(b > 0, b, 1), nan)

        elapsed = feats["days_since_last_basket"].to_numpy().astype(float)
        hk = hist["household_key"].map(idx_of).to_numpy()
        age = (t0 - hist["DAY"]).to_numpy()

        # --- daily presence matrix: P[i, a] = household i shopped on day t0 - a (a = 0..L-1) ---
        P = np.zeros((n, L), dtype=bool)
        P[hk, np.minimum(age, L - 1)] = True
        C = np.concatenate([np.zeros((n, 1), dtype=np.int32), P.cumsum(axis=1, dtype=np.int32)], axis=1)  # C[:, a] = days in last a

        def days_in(last):  # shopping days in (t0 - last, t0]
            return C[:, min(last, L)].astype(float)

        # 1. window frequency
        for d in [7, 14, 60, 90, 180, 365]:
            feats[f"shopping_days_{d}d"] = days_in(d)
        for d in [120, 365]:
            w = window(d).groupby("household_key")
            feats[f"baskets_count_{d}d"] = col(w["BASKET_ID"].nunique(), 0)
            feats[f"spend_{d}d"] = col(w["basket_spend"].sum(), 0)

        # 2. weekly activity (week 0 = the 7 days ending at t0)
        n_weeks = 52
        wk_idx = age // 7
        in52 = wk_idx < n_weeks
        Wt = np.zeros((n, n_weeks))
        Ws = np.zeros((n, n_weeks))
        np.add.at(Wt, (hk[in52], wk_idx[in52]), 1.0)
        np.add.at(Ws, (hk[in52], wk_idx[in52]), hist["basket_spend"].to_numpy()[in52])
        A = Wt > 0
        for w in [4, 8, 26, 52]:
            feats[f"active_weeks_{w}w"] = A[:, :w].mean(axis=1)
        streak = np.where(A.all(axis=1), n_weeks, np.argmin(A, axis=1))
        feats["current_active_week_streak"] = streak.astype(float)
        run = np.zeros(n)
        best = np.zeros(n)
        for j in range(26):
            run = (run + 1) * (~A[:, j])
            best = np.maximum(best, run)
        feats["longest_inactive_week_streak_26w"] = best
        feats["mean_trips_per_active_week_26w"] = np.nan_to_num(safe_div(Wt[:, :26].sum(1), A[:, :26].sum(1)), nan=0.0)

        # 3. hit rate of past label-length windows, more horizons (windows fully before t0, inside the data)
        anchors = [t0 - H - 7 * k for k in range(52)]
        hits = np.stack([(C[:, min(t0 - d, L)] - C[:, min(t0 - d - H, L)]) > 0 for d in anchors], axis=1)
        valid = np.array([d >= 0 and t0 - d <= L for d in anchors])
        for k in [4, 12, 52]:
            v = valid[:k]
            feats[f"hist_hit_rate_{k}w"] = hits[:, :k][:, v].mean(axis=1) if v.any() else nan
        feats["hist_hit_rate_trend_8w_vs_52w"] = feats["hist_hit_rate_8w"] - feats["hist_hit_rate_52w"]

        # 4. exponentially decayed activity
        spend = hist["basket_spend"].to_numpy()
        for hl in [7, 14, 30]:
            feats[f"decayed_trips_hl{hl}"] = np.bincount(hk, weights=0.5 ** (age / hl), minlength=n)
        feats["decayed_spend_hl30"] = np.bincount(hk, weights=spend * 0.5 ** (age / 30), minlength=n)

        # 5. linear trend of weekly trips / spend (per week, positive = increasing)
        def slope(M, w):
            t = -np.arange(w, dtype=float)
            t = t - t.mean()
            y = M[:, :w]
            return ((y - y.mean(axis=1, keepdims=True)) * t).sum(axis=1) / (t ** 2).sum()
        feats["weekly_trips_slope_12w"] = slope(Wt, 12)
        feats["weekly_trips_slope_26w"] = slope(Wt, 26)
        feats["weekly_spend_slope_12w"] = slope(Ws, 12)

        # 6. window ratios
        feats["trips_ratio_7_vs_30"] = (feats["baskets_count_7d"] / 7) / (feats["baskets_count_30d"] / 30 + eps)
        feats["trips_ratio_30_vs_365"] = (feats["baskets_count_30d"] / 30) / (feats["baskets_count_365d"] / 365 + eps)
        feats["days_ratio_14_vs_90"] = (feats["shopping_days_14d"] / 14) / (feats["shopping_days_90d"] / 90 + eps)
        feats["spend_ratio_7_vs_30"] = (feats["spend_7d"] / 7) / (feats["spend_30d"] / 30 + eps)
        feats["spend_ratio_90_vs_365"] = (feats["spend_90d"] / 90) / (feats["spend_365d"] / 365 + eps)
        aov365 = safe_div(feats["spend_365d"].to_numpy(), feats["baskets_count_365d"].to_numpy())
        feats["aov_ratio_30_vs_365"] = safe_div(feats["avg_basket_spend_30d"].to_numpy(), aov365)

        # 7. gap distribution (gaps between distinct shopping days)
        gap_col = "inter_shopping_day_gap" if "inter_shopping_day_gap" in hist.columns else "inter_trip_days"
        gp = hist.loc[hist[gap_col].notna(), ["household_key", "DAY", gap_col]].rename(columns={gap_col: "gap"})
        g_all = gp.groupby("household_key")["gap"]
        g90 = gp[gp["DAY"] > t0 - 90].groupby("household_key")["gap"]
        g180 = gp[gp["DAY"] > t0 - 180].groupby("household_key")["gap"]
        g365 = gp[gp["DAY"] > t0 - 365].groupby("household_key")["gap"]
        feats["gap_p75_life"] = col(g_all.quantile(0.75), None)
        p90 = col(g_all.quantile(0.90), None)
        feats["gap_p90_life"] = p90
        feats["mean_gap_90d"] = col(g90.mean(), None)
        feats["std_gap_90d"] = col(g90.std(), None)
        med90 = col(g90.median(), None)
        feats["median_gap_90d"] = med90
        feats["median_gap_365d"] = col(g365.median(), None)
        feats["max_gap_365d"] = np.fmax(col(g365.max(), None), elapsed)
        feats["gap_skew_life"] = col(g_all.skew(), None)
        feats["n_long_gaps_365d"] = col((gp.loc[gp["DAY"] > t0 - 365, "gap"] > 14)
                                        .groupby(gp.loc[gp["DAY"] > t0 - 365, "household_key"]).sum(), 0)
        feats["share_gaps_within_h_life"] = col((gp["gap"] <= H).groupby(gp["household_key"]).mean(), None)
        g180_rows = gp[gp["DAY"] > t0 - 180]
        feats["share_gaps_within_h_180d"] = col((g180_rows["gap"] <= H).groupby(g180_rows["household_key"]).mean(), None)

        # 8. elapsed time vs the household's own cycle
        feats["elapsed_vs_median_gap_90d"] = safe_div(elapsed, med90)
        feats["elapsed_vs_p90_gap_life"] = safe_div(elapsed, p90)
        feats["elapsed_minus_mean_gap_180d"] = elapsed - feats["mean_gap_180d"].to_numpy()
        e_row = elapsed[gp["household_key"].map(idx_of).to_numpy()]
        gv = gp["gap"].to_numpy()
        at_risk = gv > e_row
        hit = at_risk & (gv <= e_row + H)
        gi = gp["household_key"].map(idx_of).to_numpy()
        n_risk = np.bincount(gi, weights=at_risk, minlength=n)
        feats["personal_return_prob_raw"] = safe_div(np.bincount(gi, weights=hit, minlength=n), n_risk)
        rem = pd.Series(gv[at_risk] - e_row[at_risk]).groupby(gi[at_risk]).median()
        feats["expected_days_to_next_trip"] = rem.reindex(np.arange(n)).to_numpy()
        n_gaps = np.bincount(gi, minlength=n)
        feats["elapsed_gap_percentile_life"] = safe_div(np.bincount(gi, weights=gv <= e_row, minlength=n), n_gaps)

        # 9. weekday pattern (DAY mod 7; the dataset has no calendar date)
        d180 = hist[hist["DAY"] > t0 - 180].drop_duplicates(["household_key", "DAY"])
        dow = np.zeros((n, 7))
        np.add.at(dow, (d180["household_key"].map(idx_of).to_numpy(), d180["DAY"].to_numpy() % 7), 1.0)
        tot = dow.sum(axis=1, keepdims=True)
        pr = np.where(tot > 0, dow / np.where(tot > 0, tot, 1), 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -(np.where(pr > 0, pr * np.log(pr), 0)).sum(axis=1)
        feats["dow_entropy_180d"] = np.where(tot[:, 0] > 0, ent, nan)
        feats["top_dow_share_180d"] = np.where(tot[:, 0] > 0, pr.max(axis=1), nan)

        # 10. basket structure, more windows
        feats["aov_365d"] = aov365
        feats["avg_items_per_basket_30d"] = col(window(30).groupby("household_key")["basket_items"].mean(), 0)
        feats["avg_items_per_basket_365d"] = col(window(365).groupby("household_key")["basket_items"].mean(), 0)
        w90 = window(90)
        feats["std_basket_items_90d"] = col(w90.groupby("household_key")["basket_items"].std(), 0)
        feats["large_basket_ratio_90d"] = col((w90["basket_spend"] >= 50).groupby(w90["household_key"]).mean(), 0)
        last = hist.sort_values(["DAY", "BASKET_ID"]).groupby("household_key").last()
        feats["last_basket_spend"] = col(last["basket_spend"], None)
        feats["last_basket_items"] = col(last["basket_items"], None)
        feats["last_basket_vs_avg_spend"] = safe_div(feats["last_basket_spend"].to_numpy(), aov365)

        # 11. category activity
        cats = [c for c in PRODUCT_CATEGORIES if c != "gas"]
        if self.hh_cat_days is not None:
            cd = self.hh_cat_days
            cd = cd[(cd["DAY"] <= t0) & (cd["DAY"] > t0 - 90)]
            cd30 = cd[cd["DAY"] > t0 - 30]
            cnt = cd30.groupby(["household_key", "category"])["DAY"].nunique().unstack()
            for c in cats:
                feats[f"category_days_30d_{c}"] = col(cnt[c], 0) if c in cnt.columns else 0.0
            feats["n_categories_30d"] = col(cd30.groupby("household_key")["category"].nunique(), 0)
            feats["n_categories_90d"] = col(cd.groupby("household_key")["category"].nunique(), 0)
        else:
            for c in cats:
                feats[f"category_days_30d_{c}"] = 0.0
            feats["n_categories_30d"] = 0.0
            feats["n_categories_90d"] = 0.0

        # 12. department breadth, more windows
        if self.hh_dept_days is not None:
            hd = self.hh_dept_days
            hd = hd[(hd["DAY"] <= t0) & (hd["DAY"] > t0 - L)]
            feats["dept_breadth_30d"] = col(hd[hd["DAY"] > t0 - 30].groupby("household_key")["DEPARTMENT"].nunique(), 0)
            feats["dept_breadth_365d"] = col(hd[hd["DAY"] > t0 - 365].groupby("household_key")["DEPARTMENT"].nunique(), 0)
            recent = hd[hd["DAY"] > t0 - 90][["household_key", "DEPARTMENT"]].drop_duplicates()
            before = hd[hd["DAY"] <= t0 - 90][["household_key", "DEPARTMENT"]].drop_duplicates()
            new = recent.merge(before, how="left", indicator=True)
            new = new[new["_merge"] == "left_only"]
            feats["new_depts_90d"] = col(new.groupby("household_key")["DEPARTMENT"].size(), 0)
        else:
            feats["dept_breadth_30d"] = feats["dept_breadth_365d"] = feats["new_depts_90d"] = 0.0

        # 13. price & promotion, more windows
        def share(w, num, sign=1.0):
            if num not in w.columns:
                return np.zeros(n)
            g = w.groupby("household_key")
            return np.nan_to_num(col(sign * g[num].sum(), 0) / col(g["basket_spend"].sum(), nan), nan=0.0)
        w30, w365 = window(30), window(365)
        feats["discount_share_30d"] = share(w30, "retail_discount", -1.0)
        feats["discount_share_365d"] = share(w365, "retail_discount", -1.0)
        feats["coupon_basket_ratio_365d"] = (col(w365.groupby("household_key")["used_coupon"].mean(), 0)
                                             if "used_coupon" in hist.columns else 0.0)
        feats["private_label_share_365d"] = share(w365, "private_spend")
        feats["perishable_spend_ratio_30d"] = share(w30, "perishable_spend")
        if "is_gas_only" in hist.columns:
            gas = hist[hist["is_gas_only"].astype(bool)]
            feats["gas_only_trips_90d"] = col(gas[gas["DAY"] > t0 - 90].groupby("household_key")["BASKET_ID"].nunique(), 0)
            feats["days_since_last_gas_trip"] = col(t0 - gas.groupby("household_key")["DAY"].max(), L + 1)
        else:
            feats["gas_only_trips_90d"] = 0.0
            feats["days_since_last_gas_trip"] = L + 1
        if self.redemptions is not None and not self.redemptions.empty:
            red = self.redemptions[(self.redemptions["DAY"] <= t0) & (self.redemptions["DAY"] > t0 - 365)]
            feats["redemptions_365d"] = col(red.groupby("household_key")["COUPON_UPC"].count(), 0)
        else:
            feats["redemptions_365d"] = 0.0

        # 14. campaign types and coverage (schedules are known in advance)
        if self.campaigns is not None and not self.campaigns.empty:
            camp = self.campaigns[self.campaigns["START_DAY"] <= t0]
            desc_col = next((c for c in camp.columns if c.startswith("DESCRIPTION")), None)
            active = camp[camp["END_DAY"] >= t0]
            for t in ["A", "B", "C"]:
                sub = camp[camp[desc_col] == f"Type{t}"] if desc_col else camp.iloc[:0]
                if t != "A":
                    feats[f"type_{t.lower()}_campaigns_received_total"] = col(sub.groupby("household_key")["CAMPAIGN"].nunique(), 0)
                act = active[active[desc_col] == f"Type{t}"] if desc_col else active.iloc[:0]
                feats[f"active_type_{t.lower()}"] = hh.isin(set(act["household_key"])).astype(int).to_numpy()
            c90 = camp[camp["END_DAY"] > t0 - 90]
            M = np.zeros((n, 92))
            s = np.clip(c90["START_DAY"].to_numpy() - (t0 - 89), 0, 90)
            e = np.clip(c90["END_DAY"].to_numpy() - (t0 - 89), -1, 89) + 1
            ci = c90["household_key"].map(idx_of).to_numpy()
            ok = ~np.isnan(ci.astype(float)) & (e > s)
            np.add.at(M, (ci[ok].astype(int), s[ok]), 1)
            np.add.at(M, (ci[ok].astype(int), e[ok]), -1)
            feats["campaign_days_covered_90d"] = (M.cumsum(axis=1)[:, :90] > 0).sum(axis=1).astype(float)
        else:
            for c in ["type_b_campaigns_received_total", "type_c_campaigns_received_total", "active_type_a",
                      "active_type_b", "active_type_c", "campaign_days_covered_90d"]:
                feats[c] = 0

        # 15. store network, more
        feats["n_stores_30d"] = col(w30.groupby("household_key")["STORE_ID"].nunique(), 0)
        ts = w365.groupby(["household_key", "STORE_ID"])["BASKET_ID"].nunique()
        feats["primary_store_trip_share_365d"] = col(ts.groupby("household_key").max() / ts.groupby("household_key").sum(), 0)
        if "primary_store_id" in feats.columns:
            ps = hist["household_key"].map(feats.set_index("household_key")["primary_store_id"]).to_numpy()
            other = hist[hist["STORE_ID"].astype("float64").to_numpy() != ps]
            feats["days_since_last_other_store_trip"] = col(t0 - other.groupby("household_key")["DAY"].max(), L + 1)
        else:
            feats["days_since_last_other_store_trip"] = L + 1
        seen = hist[hist["DAY"] <= t0 - 90][["household_key", "STORE_ID"]].drop_duplicates()
        r90 = w90[["household_key", "STORE_ID", "BASKET_ID"]].merge(seen, how="left", indicator=True)
        feats["new_store_trip_share_90d"] = col((r90["_merge"] == "left_only").groupby(r90["household_key"]).mean(), 0)

        # 16. time of day, longer window
        if "trans_time" in hist.columns:
            hour = (w365["trans_time"].astype(float) // 100).groupby(w365["household_key"])
            feats["avg_trip_hour_365d"] = col(hour.mean(), None)
            feats["std_trip_hour_365d"] = col(hour.std(), None)
        else:
            feats["avg_trip_hour_365d"] = feats["std_trip_hour_365d"] = nan

        # 17. tenure
        full = self.baskets[self.baskets["DAY"] <= t0]
        life_spend = col(full.groupby("household_key")["basket_spend"].sum(), 0)
        tenure = feats["days_since_first_purchase"].to_numpy()
        feats["lifetime_spend"] = life_spend
        feats["lifetime_spend_per_week"] = np.nan_to_num(safe_div(life_spend, tenure) * 7.0, nan=0.0)
        fa = full["household_key"].map(idx_of).to_numpy()
        weeks = pd.Series((t0 - full["DAY"].to_numpy()) // 7).groupby(fa).nunique().reindex(np.arange(n)).fillna(0).to_numpy()
        feats["active_week_share_lifetime"] = np.nan_to_num(safe_div(weeks, np.ceil(tenure / 7)), nan=0.0)

        return feats

    def extract_multi_cutoff_features(self, cutoffs: List[int]) -> pd.DataFrame:
        """Extract and concatenate features across multiple cutoff dates."""
        dfs = []
        for t0 in cutoffs:
            logger.info(f"Extracting Point-in-Time features for cutoff t_0={t0}...")
            dfs.append(self.extract_features_for_cutoff(t0))
        return pd.concat(dfs, ignore_index=True)
