"""
Multi-Dimensional Point-in-Time Feature Engineering Module
Guarantees absolute absence of data leakage (strictly DAY <= t_0).
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging
import warnings
from functools import cached_property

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
    # --- Round 5: features derived directly from the EDA findings (see EDA_POOL_GROUPS in production.py) ---
    "eda_freq_recency": [f"freq_x_recency_{d}d" for d in (30, 60, 90, 180, 365)]
                        + ["shopdays_x_recency_28d", "shopdays_x_recency_90d"],
    "eda_regularity": [f"cv_gap_{d}d" for d in (30, 60, 90, 180, 365)]
                      + ["cv_gap_last5", "gap_mad_ratio_90d", "gap_mad_ratio_180d",
                         "cv_weekly_trips_12w", "cv_weekly_trips_26w", "cv_weekly_trips_52w"],
    "eda_week_rhythm": ["share_weeks_multi_trip_26w", "share_weeks_multi_trip_52w", "mean_weekly_trips_12w",
                        "mean_weekly_trips_52w", "std_weekly_trips_26w", "median_weekly_trips_26w",
                        "cv_weekly_spend_26w"],
    "eda_overdue": ["overdue_days_vs_median_90d", "overdue_days_vs_median_180d", "overdue_days_vs_median_365d",
                    "overdue_days_vs_median_life", "elapsed_vs_mean_gap_90d", "elapsed_vs_mean_gap_180d",
                    "elapsed_vs_mean_gap_365d", "elapsed_vs_p75_gap_life", "elapsed_vs_median_gap_life",
                    "is_overdue_median_90d", "elapsed_z_90d", "elapsed_z_180d", "overdue_days_vs_p75_life"],
    "eda_spend_intensity": ["spend_per_shopping_day_30d", "spend_per_shopping_day_90d",
                            "spend_per_shopping_day_180d", "spend_per_shopping_day_365d",
                            "depts_per_trip_30d", "depts_per_trip_365d", "spend_pct_rank_90d",
                            "spend_pct_rank_365d"],
    "eda_tenure": ["first_purchase_day", "recent_vs_lifetime_weekly_trips", "is_new_household_90d"],
    "eda_campaign": ["campaigns_received_90d", "campaigns_received_365d", "days_since_first_campaign",
                     "campaigns_per_trip_365d"],
    "eda_demographic_flag": ["has_demographics"],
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

# --- Feature settings (windows in days unless named otherwise) ---
BASE_COUNT_WINDOWS = (14, 30, 60, 90, 180)
BASE_SPEND_WINDOWS = (30, 90, 180)
DEMOGRAPHIC_COLUMNS = ("classification_1", "classification_2", "classification_3", "HOMEOWNER_DESC",
                       "classification_4", "classification_5", "KID_CATEGORY_DESC")
SURVIVAL_PRIOR_WEIGHT = 2.0        # pseudo-gaps pulling a household's return rate toward the population
SHOPPING_DAY_WINDOWS = (7, 14, 60, 90, 180, 365)
LONG_COUNT_WINDOWS = (120, 365)
N_WEEKS = 52                       # weekly activity matrix: the 52 weeks ending at t0
ACTIVE_WEEK_WINDOWS = (4, 8, 26, 52)
STREAK_WEEKS = 26                  # window for the longest run of inactive weeks
HIT_RATE_WEEKS = (4, 12, 52)
DECAY_HALF_LIVES = (7, 14, 30)     # days after which a trip counts half
LONG_GAP_DAYS = 14                 # a break longer than two weeks
LARGE_BASKET_USD = 50
SMALL_BASKET_USD = 10
CAMPAIGN_COVERAGE_DAYS = 90
EPS = 1e-5


def _safe_div(a, b):
    """a / b where b > 0, NaN elsewhere."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(b > 0, a / np.where(b > 0, b, 1), np.nan)


def _gap_column(hist: pd.DataFrame) -> str:
    """Gap between DISTINCT shopping days when available (test fixtures may only have inter_trip_days)."""
    return "inter_shopping_day_gap" if "inter_shopping_day_gap" in hist.columns else "inter_trip_days"


def _merge_metric(feats: pd.DataFrame, series: pd.Series, name: str, fill) -> pd.DataFrame:
    """Left-join a per-household series as column `name`; fill=None keeps NaN."""
    out = feats.merge(series.rename(name).reset_index(), on="household_key", how="left")
    if fill is not None:
        out[name] = out[name].fillna(fill)
    return out


def _aov_365d(feats: pd.DataFrame) -> np.ndarray:
    return _safe_div(feats["spend_365d"].to_numpy(), feats["baskets_count_365d"].to_numpy())


class _CutoffContext:
    """Per-cutoff inputs shared by the round-3 and round-4 feature steps. Heavy matrices are built on first use."""

    def __init__(self, feats: pd.DataFrame, hist: pd.DataFrame, t0: int, lookback_days: int):
        self.t0, self.L, self.H = t0, lookback_days, time_config.prediction_window_days
        self.hist = hist
        self.hh = feats["household_key"]
        self.n = len(self.hh)
        self.idx_of = pd.Series(np.arange(self.n), index=self.hh.to_numpy())
        self.elapsed = feats["days_since_last_basket"].to_numpy().astype(float)
        self.hk = hist["household_key"].map(self.idx_of).to_numpy()   # row -> household index
        self.age = (t0 - hist["DAY"]).to_numpy()                         # days before t0
        gap_col = _gap_column(hist)
        # gaps between distinct shopping days (stored on the later day)
        self.gaps = hist.loc[hist[gap_col].notna(), ["household_key", "DAY", gap_col]].rename(columns={gap_col: "gap"})
        self._windows = {}

    @cached_property
    def C(self) -> np.ndarray:
        """C[i, a] = number of distinct shopping days of household i in the last a days (a = 0..L)."""
        present = np.zeros((self.n, self.L), dtype=bool)
        present[self.hk, np.minimum(self.age, self.L - 1)] = True
        return np.concatenate([np.zeros((self.n, 1), dtype=np.int32), present.cumsum(axis=1, dtype=np.int32)], axis=1)

    def _weekly(self, values: np.ndarray) -> np.ndarray:
        """Sum of `values` per household for the N_WEEKS weeks ending at t0 (week 0 = the 7 days ending at t0)."""
        wk = self.age // 7
        keep = wk < N_WEEKS
        out = np.zeros((self.n, N_WEEKS))
        np.add.at(out, (self.hk[keep], wk[keep]), values[keep])
        return out

    @cached_property
    def weekly_trips(self) -> np.ndarray:
        return self._weekly(np.ones(len(self.hist)))

    @cached_property
    def weekly_spend(self) -> np.ndarray:
        return self._weekly(self.hist["basket_spend"].to_numpy())

    def col(self, series, fill=np.nan):
        """Align a per-household series to the feature rows; fill=None keeps NaN."""
        s = series.reindex(self.hh)
        return s.fillna(fill).to_numpy() if fill is not None else s.to_numpy()

    def window(self, days):
        """Baskets in (t0 - days, t0], cached."""
        if days not in self._windows:
            self._windows[days] = self.hist[self.hist["DAY"] > self.t0 - days]
        return self._windows[days]

    def shopping_days_in(self, days):
        return self.C[:, min(days, self.L)].astype(float)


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
        extended_features: also emit the 173 features of FEATURE_GROUPS (needs the side tables
            below). Off by default so the extractor works on the basket table alone; the production
            model uses the full pool (src/features/production.py: make_extractor).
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
        """Extract all features for a single cutoff date t_0 (one row per household)."""
        hist = self._history(t0)
        feats = self.all_households.copy()
        feats["cutoff_day"] = t0
        for step in (self._base_recency_cycle, self._base_frequency, self._base_spend_basket,
                     self._base_marketing, self._base_store):
            feats = step(feats, hist, t0)
        if self.extended_features:
            with warnings.catch_warnings():  # ~170 column inserts; the frame is consolidated right after
                warnings.simplefilter("ignore", pd.errors.PerformanceWarning)
                feats = self._add_extended_features(feats, hist, t0)
            feats = feats.copy()
        feats = self._add_demographics(feats)
        helpers = ["last_trip_day", "last_perish_day", "primary_store_spend", "primary_store_id"]
        return feats.drop(columns=[c for c in helpers if c in feats.columns])

    def _history(self, t0: int) -> pd.DataFrame:
        """Baskets in (t0 - lookback_days, t0]. Every "N-day" window below uses DAY > t0 - N (exactly N days)."""
        return self.baskets[(self.baskets["DAY"] <= t0) & (self.baskets["DAY"] > t0 - self.lookback_days)].copy()

    # ----- the 27 features built first (BASE_GROUPS) -----

    def _base_recency_cycle(self, feats, hist, t0):
        L = self.lookback_days
        latest = hist.groupby("household_key")["DAY"].max().rename("last_trip_day").reset_index()
        feats = feats.merge(latest, on="household_key", how="left")
        feats["days_since_last_basket"] = (t0 - feats["last_trip_day"]).fillna(L + 1)

        perish = hist[hist["has_perishable"] == True]  # noqa: E712 (column may be object-typed in fixtures)
        if perish.empty:
            feats["days_since_last_perishable"] = L + 1
        else:
            latest_p = perish.groupby("household_key")["DAY"].max().rename("last_perish_day").reset_index()
            feats = feats.merge(latest_p, on="household_key", how="left")
            feats["days_since_last_perishable"] = (t0 - feats["last_perish_day"]).fillna(L + 1)

        # cycle between DISTINCT shopping days (same-day repeat baskets would read as 0-day cycles)
        gap_col = _gap_column(hist)
        stats = hist.groupby("household_key")[gap_col].agg(["median", "std"]).reset_index()
        stats.columns = ["household_key", "median_inter_trip", "std_inter_trip"]
        feats = feats.merge(stats, on="household_key", how="left")
        known_cadence = feats["median_inter_trip"].notna()
        feats["median_inter_trip"] = feats["median_inter_trip"].fillna(L)
        feats["std_inter_trip"] = feats["std_inter_trip"].fillna(0)

        # Urgency ratio (personal lateness). Households without an observed cycle are measured against the
        # population's median cycle, so a household with no recent trips reads as overdue, not "on rhythm".
        population_cadence = hist[gap_col].median()
        if pd.isna(population_cadence) or population_cadence <= 0:
            population_cadence = 1.0
        cadence = feats["median_inter_trip"].where(known_cadence, population_cadence).clip(lower=1.0)
        feats["urgency_ratio"] = feats["days_since_last_basket"] / cadence
        return feats

    @staticmethod
    def _base_frequency(feats, hist, t0):
        for window in BASE_COUNT_WINDOWS:
            counts = hist[hist["DAY"] > t0 - window].groupby("household_key")["BASKET_ID"].nunique()
            feats = _merge_metric(feats, counts, f"baskets_count_{window}d", 0)
        feats["frequency_momentum_30_vs_90"] = (feats["baskets_count_30d"] / 30.0) / ((feats["baskets_count_90d"] / 90.0) + EPS)
        return feats

    @staticmethod
    def _base_spend_basket(feats, hist, t0):
        for window in BASE_SPEND_WINDOWS:
            spend = hist[hist["DAY"] > t0 - window].groupby("household_key")["basket_spend"].sum()
            feats = _merge_metric(feats, spend, f"spend_{window}d", 0)
        feats["aov_90d"] = feats["spend_90d"] / (feats["baskets_count_90d"] + EPS)
        sub90 = hist[hist["DAY"] > t0 - 90]
        if sub90.empty:
            feats["avg_items_per_basket_90d"] = 0
            feats["perishable_basket_ratio_90d"] = 0
            return feats
        feats = _merge_metric(feats, sub90.groupby("household_key")["basket_items"].mean(), "avg_items_per_basket_90d", 0)
        feats = _merge_metric(feats, sub90.groupby("household_key")["has_perishable"].mean(), "perishable_basket_ratio_90d", 0)
        return feats

    def _base_marketing(self, feats, hist, t0):
        if self.campaigns is not None and not self.campaigns.empty:
            camp = self.campaigns
            active = camp[(camp["START_DAY"] <= t0) & (camp["END_DAY"] >= t0)]
            feats["is_targeted_by_active_campaign"] = feats["household_key"].isin(set(active["household_key"].unique())).astype(int)
        else:
            feats["is_targeted_by_active_campaign"] = 0
        if self.redemptions is not None and not self.redemptions.empty:
            red = self.redemptions[(self.redemptions["DAY"] <= t0) & (self.redemptions["DAY"] > t0 - 180)]
            feats = _merge_metric(feats, red.groupby("household_key")["COUPON_UPC"].count(), "coupon_redemption_count_180d", 0)
        else:
            feats["coupon_redemption_count_180d"] = 0
        return feats

    @staticmethod
    def _base_store(feats, hist, t0):
        """Primary store (most spend) and the share of spend there. primary_store_id stays internal:
        a store ID has no numeric order, and as a 228-level categorical it overfit on validation."""
        if hist.empty:
            feats["primary_store_id"] = 0
            feats["store_loyalty_index"] = 0
            return feats
        store_spend = hist.groupby(["household_key", "STORE_ID"])["basket_spend"].sum().reset_index()
        primary = (store_spend.sort_values(["household_key", "basket_spend"], ascending=[True, False])
                   .groupby("household_key").first().reset_index()
                   .rename(columns={"STORE_ID": "primary_store_id", "basket_spend": "primary_store_spend"}))
        feats = feats.merge(primary[["household_key", "primary_store_id", "primary_store_spend"]], on="household_key", how="left")
        total = hist.groupby("household_key")["basket_spend"].sum()
        feats["store_loyalty_index"] = (feats["primary_store_spend"] / (feats["household_key"].map(total) + EPS)).fillna(0).clip(0, 1)
        feats["primary_store_id"] = feats["primary_store_id"].fillna(0).astype("float64")
        return feats

    def _add_demographics(self, feats):
        if self.demographics is None:
            return feats
        cols = ["household_key"] + [c for c in DEMOGRAPHIC_COLUMNS if c in self.demographics.columns]
        feats = feats.merge(self.demographics[cols], on="household_key", how="left")
        for c in cols[1:]:
            feats[c] = feats[c].fillna("UNKNOWN").astype("category")   # missing = its own category
        return feats

    # ----- extended pool (FEATURE_GROUPS), opt-in -----

    def _add_extended_features(self, feats: pd.DataFrame, hist: pd.DataFrame, t0: int) -> pd.DataFrame:
        """
        The 173 extended features, in four rounds. Inputs restricted to DAY <= t0. Columns missing from the
        basket table (e.g. synthetic test fixtures) give neutral defaults.
        """
        for step in (self._r1_category_breadth, self._r1_gas_trips, self._r1_regularity, self._r1_basket_mix,
                     self._r1_coupon_campaign, self._r1_causal_store):
            feats = step(feats, hist, t0)
        feats = self._add_temporal_dynamics_features(feats, hist, t0)
        ctx = _CutoffContext(feats, hist, t0, self.lookback_days)
        feats = self._add_round3_features(feats, ctx)
        return self._add_round4_features(feats, ctx)

    def _r1_category_breadth(self, feats, hist, t0):
        """EDA: within the 6-15 baskets tier, buying from more departments goes with a higher return rate."""
        if self.hh_dept_days is not None:
            hd = self.hh_dept_days
            hd = hd[(hd["DAY"] <= t0) & (hd["DAY"] > t0 - 90)]
            feats = _merge_metric(feats, hd.groupby("household_key")["DEPARTMENT"].nunique(), "dept_breadth_90d", 0)
        else:
            feats["dept_breadth_90d"] = 0
        sub90 = hist[hist["DAY"] > t0 - 90]
        if "n_departments" in sub90.columns:
            feats = _merge_metric(feats, sub90.groupby("household_key")["n_departments"].mean(), "avg_departments_per_basket_90d", 0)
        else:
            feats["avg_departments_per_basket_90d"] = 0
        return feats

    @staticmethod
    def _r1_gas_trips(feats, hist, t0):
        """EDA: 95.8% of gas baskets contain nothing else."""
        if "is_gas_only" not in hist.columns:
            feats["gas_only_trip_ratio_90d"] = 0
            feats["non_gas_baskets_count_30d"] = feats["baskets_count_30d"]
            return feats
        sub90 = hist[hist["DAY"] > t0 - 90]
        feats = _merge_metric(feats, sub90.groupby("household_key")["is_gas_only"].mean(), "gas_only_trip_ratio_90d", 0)
        sub30 = hist[(hist["DAY"] > t0 - 30) & (~hist["is_gas_only"].astype(bool))]
        return _merge_metric(feats, sub30.groupby("household_key")["BASKET_ID"].nunique(), "non_gas_baskets_count_30d", 0)

    @staticmethod
    def _r1_regularity(feats, hist, t0):
        """Coefficient of variation of the gaps between distinct shopping days; NaN with fewer than 2 gaps."""
        gaps = hist.groupby("household_key")[_gap_column(hist)]
        cv = gaps.std() / gaps.mean().replace(0, np.nan)
        cv[gaps.count() < 2] = np.nan
        return _merge_metric(feats, cv, "cv_inter_trip", None)

    @staticmethod
    def _r1_basket_mix(feats, hist, t0):
        sub90 = hist[hist["DAY"] > t0 - 90]
        if not {"private_spend", "perishable_spend"}.issubset(sub90.columns):
            feats["private_label_share_90d"] = 0
            feats["perishable_spend_ratio_90d"] = 0
            return feats
        g90 = sub90.groupby("household_key")
        spend90 = g90["basket_spend"].sum().replace(0, np.nan)
        feats = _merge_metric(feats, g90["private_spend"].sum() / spend90, "private_label_share_90d", 0)
        return _merge_metric(feats, g90["perishable_spend"].sum() / spend90, "perishable_spend_ratio_90d", 0)

    def _r1_coupon_campaign(self, feats, hist, t0):
        sub90 = hist[hist["DAY"] > t0 - 90]
        if "used_coupon" in sub90.columns:
            feats = _merge_metric(feats, sub90.groupby("household_key")["used_coupon"].mean(), "coupon_basket_ratio_90d", 0)
        else:
            feats["coupon_basket_ratio_90d"] = 0
        if self.redemptions is not None and not self.redemptions.empty:
            red = self.redemptions[self.redemptions["DAY"] <= t0]
            feats = _merge_metric(feats, t0 - red.groupby("household_key")["DAY"].max(),
                                  "days_since_last_coupon_redemption", self.lookback_days + 1)
        else:
            feats["days_since_last_coupon_redemption"] = self.lookback_days + 1
        if self.campaigns is None or self.campaigns.empty:
            feats["campaigns_received_180d"] = 0
            feats["active_campaign_count"] = 0
            feats["days_until_active_campaign_end"] = 0
            return feats
        camp = self.campaigns
        received = camp[(camp["START_DAY"] <= t0) & (camp["START_DAY"] > t0 - 180)]
        feats = _merge_metric(feats, received.groupby("household_key")["CAMPAIGN"].nunique(), "campaigns_received_180d", 0)
        active = camp[(camp["START_DAY"] <= t0) & (camp["END_DAY"] >= t0)]
        feats = _merge_metric(feats, active.groupby("household_key")["CAMPAIGN"].nunique(), "active_campaign_count", 0)
        return _merge_metric(feats, active.groupby("household_key")["END_DAY"].max() - t0, "days_until_active_campaign_end", 0)

    def _r1_causal_store(self, feats, hist, t0):
        """In-store display / mailer intensity at the primary store in the week that contains t0."""
        if self.causal_store_week is None or "primary_store_id" not in feats.columns:
            feats["primary_store_display_items"] = 0
            feats["primary_store_mailer_items"] = 0
            return feats
        wk = self.causal_store_week[self.causal_store_week["WEEK_NO"] == day_to_week(t0)].set_index("STORE_ID")
        store = feats["primary_store_id"]
        feats["primary_store_display_items"] = store.map(wk["display_items"]).fillna(0).astype("float64").values
        feats["primary_store_mailer_items"] = store.map(wk["mailer_items"]).fillna(0).astype("float64").values
        return feats

    # ----- round 2: timing of shopping days -----

    def _add_temporal_dynamics_features(self, feats: pd.DataFrame, hist: pd.DataFrame, t0: int) -> pd.DataFrame:
        """Round-2 research features built on the timing of shopping DAYS (DAY <= t0 only)."""
        for step in (self._td_personal_survival, self._td_hit_rate_history, self._td_activity_consistency,
                     self._td_tenure, self._td_spend_trend, self._td_calendar):
            step(feats, hist, t0)
        return feats

    @staticmethod
    def _td_personal_survival(feats, hist, t0):
        """P(next trip within the label window | already e days since the last trip), from the household's
        own completed gaps, shrunk toward the population estimate with weight SURVIVAL_PRIOR_WEIGHT."""
        horizon = time_config.prediction_window_days
        hh = feats["household_key"]
        gap_col = _gap_column(hist)
        gaps = hist.loc[hist[gap_col].notna(), ["household_key", gap_col]].rename(columns={gap_col: "gap"})
        elapsed = feats.set_index("household_key")["days_since_last_basket"]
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
        a = SURVIVAL_PRIOR_WEIGHT
        feats["personal_return_prob"] = ((agg["hit"] + a * prior) / (agg["at_risk"] + a)).to_numpy()
        feats["n_observed_gaps"] = agg["n_gaps"].to_numpy()

    def _td_hit_rate_history(self, feats, hist, t0):
        """Share of past label-length windows (fully observed before t0) in which the household shopped."""
        horizon = time_config.prediction_window_days
        hh = feats["household_key"]
        days = hist.drop_duplicates(["household_key", "DAY"])[["household_key", "DAY"]]
        anchors = [t0 - horizon - 7 * k for k in range(24)]
        anchors = [d for d in anchors if d - (t0 - self.lookback_days) >= 0]
        day_arr = days["DAY"].to_numpy()
        hits = {d: days.loc[(day_arr > d) & (day_arr <= d + horizon), "household_key"].unique() for d in anchors}
        hit_df = pd.DataFrame({d: hh.isin(hits[d]).to_numpy() for d in anchors})
        feats["hist_hit_rate_24w"] = hit_df.mean(axis=1).to_numpy() if anchors else np.nan
        recent = anchors[:8]
        feats["hist_hit_rate_8w"] = hit_df[recent].mean(axis=1).to_numpy() if recent else np.nan

    @staticmethod
    def _td_activity_consistency(feats, hist, t0):
        hh = feats["household_key"]
        days = hist.drop_duplicates(["household_key", "DAY"])[["household_key", "DAY"]]
        gap_col = _gap_column(hist)
        elapsed = feats.set_index("household_key")["days_since_last_basket"]
        last84 = hist[hist["DAY"] > t0 - 84]
        wk = (last84["DAY"] - (t0 - 84) - 1) // 7
        feats["active_weeks_12w"] = (pd.Series(wk.to_numpy()).groupby(last84["household_key"].to_numpy()).nunique()
                                     .reindex(hh).fillna(0).to_numpy() / 12.0)
        feats["shopping_days_28d"] = days[days["DAY"] > t0 - 28].groupby("household_key")["DAY"].nunique().reindex(hh).fillna(0).to_numpy()
        recent_gaps = hist.loc[(hist[gap_col].notna()) & (hist["DAY"] > t0 - 90), ["household_key", gap_col]]
        max_gap = recent_gaps.groupby("household_key")[gap_col].max().reindex(hh)
        # include the currently open (censored) gap: a long current absence is the longest gap
        feats["max_gap_90d"] = np.fmax(max_gap.to_numpy(), elapsed.reindex(hh).to_numpy())
        last_gap = hist.loc[hist[gap_col].notna()].sort_values("DAY").groupby("household_key")[gap_col].last()
        feats["last_gap"] = last_gap.reindex(hh).to_numpy()

    def _td_tenure(self, feats, hist, t0):
        """Full history up to t0, not just the lookback window."""
        hh = feats["household_key"]
        full = self.baskets[self.baskets["DAY"] <= t0]
        first_day = full.groupby("household_key")["DAY"].min().reindex(hh)
        n_trips = full.groupby("household_key")["BASKET_ID"].nunique().reindex(hh)
        tenure = (t0 - first_day + 1).to_numpy()
        feats["days_since_first_purchase"] = np.nan_to_num(tenure, nan=0.0)
        with np.errstate(divide="ignore", invalid="ignore"):
            feats["lifetime_trips_per_week"] = np.nan_to_num(n_trips.to_numpy() / tenure * 7.0, nan=0.0)

    @staticmethod
    def _td_spend_trend(feats, hist, t0):
        feats["spend_trend_30_vs_90"] = (feats["spend_30d"] / 30.0) / (feats["spend_90d"] / 90.0 + EPS)
        if "retail_discount" not in hist.columns:
            feats["discount_share_90d"] = 0.0
            return
        s90 = hist[hist["DAY"] > t0 - 90].groupby("household_key")
        disc = (-s90["retail_discount"].sum()) / s90["basket_spend"].sum().replace(0, np.nan)
        feats["discount_share_90d"] = disc.reindex(feats["household_key"]).fillna(0).to_numpy()

    @staticmethod
    def _td_calendar(feats, hist, t0):
        """Holiday-week days inside the prediction window (the calendar is known in advance)."""
        window_days = np.arange(t0 + 1, t0 + time_config.prediction_window_days + 1)
        feats["holiday_days_in_window"] = int(sum(day_to_week(d) in HOLIDAY_WEEKS for d in window_days))

    # ----- round 3: wider pool -----

    def _add_round3_features(self, feats: pd.DataFrame, ctx: "_CutoffContext") -> pd.DataFrame:
        """Round-3 candidates: per-category recency/share, gap dynamics, more windows, basket structure,
        time of day, store network and campaign history. Lookback window unless stated otherwise."""
        for step in (self._r3_categories, self._r3_gap_dynamics, self._r3_multi_window, self._r3_basket_structure,
                     self._r3_shopping_time, self._r3_store_network, self._r3_campaign_history):
            step(feats, ctx)
        return feats

    def _r3_categories(self, feats, ctx):
        t0, L = ctx.t0, ctx.L
        if self.hh_cat_days is None:
            for c in PRODUCT_CATEGORIES:
                feats[f"days_since_last_{c}"] = L + 1
                feats[f"spend_share_90d_{c}"] = 0.0
            return
        cd = self.hh_cat_days
        cd = cd[(cd["DAY"] <= t0) & (cd["DAY"] > t0 - L)]
        last = cd.groupby(["household_key", "category"])["DAY"].max().unstack()
        cd90 = cd[cd["DAY"] > t0 - 90]
        spend90 = cd90.groupby(["household_key", "category"])["spend"].sum().unstack()
        total90 = feats.set_index("household_key")["spend_90d"].replace(0, np.nan).reindex(ctx.hh).to_numpy()
        for c in PRODUCT_CATEGORIES:
            last_c = last[c] if c in last.columns else pd.Series(dtype=float)
            feats[f"days_since_last_{c}"] = ctx.col(t0 - last_c, L + 1)
            sp = spend90[c] if c in spend90.columns else pd.Series(dtype=float)
            feats[f"spend_share_90d_{c}"] = np.nan_to_num(ctx.col(sp, 0) / total90, nan=0.0)

    @staticmethod
    def _r3_gap_dynamics(feats, ctx):
        """Gaps between distinct shopping days (gap stored on the later day), sorted by day."""
        t0, col = ctx.t0, ctx.col
        gp = ctx.gaps.sort_values(["household_key", "DAY"])
        g_all = gp.groupby("household_key")["gap"]
        g180 = gp[gp["DAY"] > t0 - 180].groupby("household_key")["gap"]
        feats["min_gap_90d"] = col(gp[gp["DAY"] > t0 - 90].groupby("household_key")["gap"].min(), None)
        feats["mean_gap_180d"] = col(g180.mean(), None)
        last3 = gp.groupby("household_key").tail(3).groupby("household_key")["gap"].mean()
        with np.errstate(divide="ignore", invalid="ignore"):
            feats["gap_trend_last3_vs_median"] = col(last3 / g_all.median().replace(0, np.nan), None)
        second_last = gp.groupby("household_key").nth(-2)  # households with < 2 gaps are absent
        feats["second_last_gap"] = col(second_last.set_index("household_key")["gap"], None)
        feats["gap_iqr_180d"] = col(g180.quantile(0.75) - g180.quantile(0.25), None)
        with np.errstate(divide="ignore", invalid="ignore"):
            feats["elapsed_vs_max_gap_180d"] = feats["days_since_last_basket"].to_numpy() / col(g180.max().replace(0, np.nan), None)

    @staticmethod
    def _r3_multi_window(feats, ctx):
        feats["baskets_count_7d"] = ctx.col(ctx.window(7).groupby("household_key")["BASKET_ID"].nunique(), 0)
        for days in (7, 14, 60):
            feats[f"spend_{days}d"] = ctx.col(ctx.window(days).groupby("household_key")["basket_spend"].sum(), 0)
        feats["trips_ratio_14_vs_90"] = (feats["baskets_count_14d"] / 14) / (feats["baskets_count_90d"] / 90 + EPS)
        feats["trips_ratio_60_vs_180"] = (feats["baskets_count_60d"] / 60) / (feats["baskets_count_180d"] / 180 + EPS)
        feats["spend_ratio_30_vs_180"] = (feats["spend_30d"] / 30) / (feats["spend_180d"] / 180 + EPS)

    @staticmethod
    def _r3_basket_structure(feats, ctx):
        col, w90 = ctx.col, ctx.window(90)
        g90 = w90.groupby("household_key")
        feats["avg_distinct_items_90d"] = col(g90["distinct_items"].mean(), 0) if "distinct_items" in ctx.hist.columns else 0.0
        feats["avg_basket_spend_30d"] = col(ctx.window(30).groupby("household_key")["basket_spend"].mean(), 0)
        feats["max_basket_spend_90d"] = col(g90["basket_spend"].max(), 0)
        feats["std_basket_spend_90d"] = col(g90["basket_spend"].std(), 0)
        feats["median_basket_spend_180d"] = col(ctx.window(180).groupby("household_key")["basket_spend"].median(), 0)
        feats["small_basket_ratio_90d"] = col((w90["basket_spend"] < SMALL_BASKET_USD).groupby(w90["household_key"]).mean(), 0)
        spend_sum = g90["basket_spend"].sum().replace(0, np.nan)
        feats["coupon_discount_share_90d"] = (col(-g90["coupon_discount"].sum() / spend_sum, 0)
                                              if "coupon_discount" in ctx.hist.columns else 0.0)
        feats["spend_per_item_90d"] = col(spend_sum / g90["basket_items"].sum().replace(0, np.nan), 0)

    @staticmethod
    def _r3_shopping_time(feats, ctx):
        """TRANS_TIME is HHMM."""
        names = ["avg_trip_hour_90d", "std_trip_hour_90d", "morning_trip_share_90d", "evening_trip_share_90d"]
        if "trans_time" not in ctx.hist.columns:
            for c in names:
                feats[c] = np.nan
            return
        w90 = ctx.window(90)
        hour = (w90["trans_time"].astype(float) // 100).groupby(w90["household_key"])
        feats["avg_trip_hour_90d"] = ctx.col(hour.mean(), None)
        feats["std_trip_hour_90d"] = ctx.col(hour.std(), None)
        feats["morning_trip_share_90d"] = ctx.col(hour.apply(lambda h: (h < 12).mean()), None)
        feats["evening_trip_share_90d"] = ctx.col(hour.apply(lambda h: (h >= 18).mean()), None)

    @staticmethod
    def _r3_store_network(feats, ctx):
        col, w90, hist = ctx.col, ctx.window(90), ctx.hist
        feats["n_stores_90d"] = col(w90.groupby("household_key")["STORE_ID"].nunique(), 0)
        feats["n_stores_180d"] = col(ctx.window(180).groupby("household_key")["STORE_ID"].nunique(), 0)
        trips_store = w90.groupby(["household_key", "STORE_ID"])["BASKET_ID"].nunique()
        feats["primary_store_trip_share_90d"] = col(trips_store.groupby("household_key").max() / trips_store.groupby("household_key").sum(), 0)
        if "primary_store_id" not in feats.columns:
            feats["days_since_last_primary_store_trip"] = ctx.L + 1
            return
        ps = feats.set_index("household_key")["primary_store_id"]
        at_ps = hist[hist["STORE_ID"].astype("float64").to_numpy() == hist["household_key"].map(ps).to_numpy()]
        feats["days_since_last_primary_store_trip"] = col(ctx.t0 - at_ps.groupby("household_key")["DAY"].max(), ctx.L + 1)

    def _r3_campaign_history(self, feats, ctx):
        """Campaign schedules are known in advance; full history up to t0."""
        t0, col = ctx.t0, ctx.col
        if self.campaigns is not None and not self.campaigns.empty:
            camp = self.campaigns[self.campaigns["START_DAY"] <= t0]
            desc_col = next((c for c in camp.columns if c.startswith("DESCRIPTION")), None)
            feats["campaigns_received_total"] = col(camp.groupby("household_key")["CAMPAIGN"].nunique(), 0)
            if desc_col is not None:
                type_a = camp[camp[desc_col] == "TypeA"]
                feats["type_a_campaigns_received_total"] = col(type_a.groupby("household_key")["CAMPAIGN"].nunique(), 0)
            else:
                feats["type_a_campaigns_received_total"] = 0
            feats["days_since_last_campaign_start"] = col(t0 - camp.groupby("household_key")["START_DAY"].max(), None)
            ended = camp[camp["END_DAY"] < t0]
            feats["days_since_last_campaign_end"] = col(t0 - ended.groupby("household_key")["END_DAY"].max(), None)
        else:
            feats["campaigns_received_total"] = 0
            feats["type_a_campaigns_received_total"] = 0
            feats["days_since_last_campaign_start"] = np.nan
            feats["days_since_last_campaign_end"] = np.nan
        if self.redemptions is not None and not self.redemptions.empty:
            red = self.redemptions[self.redemptions["DAY"] <= t0]
            feats["coupons_redeemed_lifetime"] = col(red.groupby("household_key")["COUPON_UPC"].count(), 0)
        else:
            feats["coupons_redeemed_lifetime"] = 0

    # ----- round 4: second pool expansion -----

    def _add_round4_features(self, feats: pd.DataFrame, ctx: "_CutoffContext") -> pd.DataFrame:
        """
        Round-4 candidate features (96 features). Inputs restricted to DAY <= t0.
        "_life" = the whole lookback window (full history by default). Households are 1..N in order.
        Each step only reads columns written by earlier steps, so the order below is the column order.
        """
        for step in (self._r4_window_frequency, self._r4_weekly_activity, self._r4_hit_rates,
                     self._r4_decayed_activity, self._r4_trend_slopes, self._r4_window_ratios,
                     self._r4_gap_distribution, self._r4_elapsed_vs_cycle, self._r4_weekday_pattern,
                     self._r4_basket_more, self._r4_category_activity, self._r4_dept_breadth,
                     self._r4_price_promo, self._r4_campaigns, self._r4_store_more, self._r4_time_more,
                     self._r4_tenure, self._r5_eda_extra):
            step(feats, ctx)
        return feats

    def _r5_eda_extra(self, feats, ctx):
        """Round 5: features derived directly from the EDA findings (the eda_* groups). Inputs: DAY <= t0."""
        t0, n, elapsed, col = ctx.t0, ctx.n, ctx.elapsed, ctx.col
        e1 = elapsed + 1.0
        # --- frequency x recency (EDA: frequency matters more than recency; together they separate best)
        for d in (30, 60, 90, 180, 365):
            feats[f"freq_x_recency_{d}d"] = feats[f"baskets_count_{d}d"].to_numpy() / e1
        feats["shopdays_x_recency_28d"] = feats["shopping_days_28d"].to_numpy() / e1
        feats["shopdays_x_recency_90d"] = feats["shopping_days_90d"].to_numpy() / e1
        # --- regularity: CV of the gaps between shopping days, per window (EDA: irregular shoppers return less)
        gp = ctx.gaps
        stats = {}
        for d in (30, 60, 90, 180, 365):
            g = gp[gp["DAY"] > t0 - d].groupby("household_key")["gap"]
            m, sd, md = col(g.mean(), None), col(g.std(), None), col(g.median(), None)
            stats[d] = (m, sd, md)
            feats[f"cv_gap_{d}d"] = _safe_div(sd, m)
        last5 = gp.sort_values("DAY").groupby("household_key").tail(5).groupby("household_key")["gap"]
        feats["cv_gap_last5"] = _safe_div(col(last5.std(), None), col(last5.mean(), None))
        for d in (90, 180):
            w = gp[gp["DAY"] > t0 - d]
            med = w.groupby("household_key")["gap"].transform("median")
            mad = (w["gap"] - med).abs().groupby(w["household_key"]).median()
            feats[f"gap_mad_ratio_{d}d"] = _safe_div(col(mad, None), stats[d][2])
        W, S = ctx.weekly_trips, ctx.weekly_spend
        for k in (12, 26, 52):
            feats[f"cv_weekly_trips_{k}w"] = _safe_div(W[:, :k].std(axis=1), W[:, :k].mean(axis=1))
        # --- weekly rhythm (EDA: 7-day window = one full week of shopping)
        feats["share_weeks_multi_trip_26w"] = (W[:, :26] >= 2).mean(axis=1)
        feats["share_weeks_multi_trip_52w"] = (W >= 2).mean(axis=1)
        feats["mean_weekly_trips_12w"] = W[:, :12].mean(axis=1)
        feats["mean_weekly_trips_52w"] = W.mean(axis=1)
        feats["std_weekly_trips_26w"] = W[:, :26].std(axis=1)
        feats["median_weekly_trips_26w"] = np.median(W[:, :26], axis=1)
        feats["cv_weekly_spend_26w"] = _safe_div(S[:, :26].std(axis=1), S[:, :26].mean(axis=1))
        # --- days late versus the household's own cycle (EDA: personal rhythm)
        g_life = gp.groupby("household_key")["gap"]
        med_life, p75_life = col(g_life.median(), None), col(g_life.quantile(0.75), None)
        for d in (90, 180, 365):
            feats[f"overdue_days_vs_median_{d}d"] = elapsed - stats[d][2]
        feats["overdue_days_vs_median_life"] = elapsed - med_life
        for d in (90, 180, 365):
            feats[f"elapsed_vs_mean_gap_{d}d"] = _safe_div(elapsed, stats[d][0])
        feats["elapsed_vs_p75_gap_life"] = _safe_div(elapsed, p75_life)
        feats["elapsed_vs_median_gap_life"] = _safe_div(elapsed, med_life)
        feats["is_overdue_median_90d"] = (elapsed > stats[90][2]).astype(float)
        for d in (90, 180):
            feats[f"elapsed_z_{d}d"] = _safe_div(elapsed - stats[d][0], stats[d][1])
        feats["overdue_days_vs_p75_life"] = elapsed - p75_life
        # --- spend intensity and breadth within the same frequency (EDA: spend & breadth add signal per tier)
        for d in (30, 90, 180, 365):
            spend = ctx.window(d).groupby("household_key")["basket_spend"].sum()
            feats[f"spend_per_shopping_day_{d}d"] = _safe_div(col(spend, 0), ctx.shopping_days_in(d))
        if "n_departments" in ctx.hist.columns:
            for d in (30, 365):
                feats[f"depts_per_trip_{d}d"] = col(ctx.window(d).groupby("household_key")["n_departments"].mean(), None)
        else:
            feats["depts_per_trip_30d"] = np.nan
            feats["depts_per_trip_365d"] = np.nan
        for d in (90, 365):
            spend = col(ctx.window(d).groupby("household_key")["basket_spend"].sum(), 0)
            feats[f"spend_pct_rank_{d}d"] = pd.Series(spend).rank(pct=True).to_numpy()
        # --- tenure (EDA: households joined over the first 20 weeks)
        first = col(self.baskets[self.baskets["DAY"] <= t0].groupby("household_key")["DAY"].min(), None)
        feats["first_purchase_day"] = first
        feats["recent_vs_lifetime_weekly_trips"] = _safe_div(W[:, :26].mean(axis=1),
                                                             feats["lifetime_trips_per_week"].to_numpy())
        feats["is_new_household_90d"] = (t0 - first <= 90).astype(float)
        # --- campaigns (EDA: the store targets households that already shop a lot)
        if self.campaigns is not None and not self.campaigns.empty:
            camp = self.campaigns[self.campaigns["START_DAY"] <= t0]
            for d in (90, 365):
                rec = camp[camp["START_DAY"] > t0 - d]
                feats[f"campaigns_received_{d}d"] = col(rec.groupby("household_key")["CAMPAIGN"].nunique(), 0)
            feats["days_since_first_campaign"] = col(t0 - camp.groupby("household_key")["START_DAY"].min(), None)
            feats["campaigns_per_trip_365d"] = _safe_div(feats["campaigns_received_365d"].to_numpy(),
                                                         feats["baskets_count_365d"].to_numpy())
        else:
            for c in ("campaigns_received_90d", "campaigns_received_365d", "campaigns_per_trip_365d"):
                feats[c] = 0.0
            feats["days_since_first_campaign"] = np.nan
        # --- demographics declared or not (EDA: missing demographics is a signal of its own)
        known = set(self.demographics["household_key"]) if self.demographics is not None else set()
        feats["has_demographics"] = ctx.hh.isin(known).astype(float).to_numpy()

    @staticmethod
    def _r4_window_frequency(feats, ctx):
        for d in SHOPPING_DAY_WINDOWS:
            feats[f"shopping_days_{d}d"] = ctx.shopping_days_in(d)
        for d in LONG_COUNT_WINDOWS:
            w = ctx.window(d).groupby("household_key")
            feats[f"baskets_count_{d}d"] = ctx.col(w["BASKET_ID"].nunique(), 0)
            feats[f"spend_{d}d"] = ctx.col(w["basket_spend"].sum(), 0)

    @staticmethod
    def _r4_weekly_activity(feats, ctx):
        active = ctx.weekly_trips > 0
        for w in ACTIVE_WEEK_WINDOWS:
            feats[f"active_weeks_{w}w"] = active[:, :w].mean(axis=1)
        streak = np.where(active.all(axis=1), N_WEEKS, np.argmin(active, axis=1))
        feats["current_active_week_streak"] = streak.astype(float)
        run, best = np.zeros(ctx.n), np.zeros(ctx.n)
        for j in range(STREAK_WEEKS):
            run = (run + 1) * (~active[:, j])
            best = np.maximum(best, run)
        feats[f"longest_inactive_week_streak_{STREAK_WEEKS}w"] = best
        feats[f"mean_trips_per_active_week_{STREAK_WEEKS}w"] = np.nan_to_num(
            _safe_div(ctx.weekly_trips[:, :STREAK_WEEKS].sum(1), active[:, :STREAK_WEEKS].sum(1)), nan=0.0)

    @staticmethod
    def _r4_hit_rates(feats, ctx):
        """Share of past label-length windows (fully before t0, inside the data) with a trip."""
        H, L, t0 = ctx.H, ctx.L, ctx.t0
        anchors = [t0 - H - 7 * k for k in range(N_WEEKS)]
        hits = np.stack([(ctx.C[:, min(t0 - d, L)] - ctx.C[:, min(t0 - d - H, L)]) > 0 for d in anchors], axis=1)
        valid = np.array([d >= 0 and t0 - d <= L for d in anchors])
        for k in HIT_RATE_WEEKS:
            v = valid[:k]
            feats[f"hist_hit_rate_{k}w"] = hits[:, :k][:, v].mean(axis=1) if v.any() else np.nan
        feats["hist_hit_rate_trend_8w_vs_52w"] = feats["hist_hit_rate_8w"] - feats["hist_hit_rate_52w"]

    @staticmethod
    def _r4_decayed_activity(feats, ctx):
        """Trips (and spend) weighted by 0.5 ** (age / half-life): recent trips count more."""
        for hl in DECAY_HALF_LIVES:
            feats[f"decayed_trips_hl{hl}"] = np.bincount(ctx.hk, weights=0.5 ** (ctx.age / hl), minlength=ctx.n)
        spend = ctx.hist["basket_spend"].to_numpy()
        feats["decayed_spend_hl30"] = np.bincount(ctx.hk, weights=spend * 0.5 ** (ctx.age / 30), minlength=ctx.n)

    @staticmethod
    def _r4_trend_slopes(feats, ctx):
        """Least-squares slope of weekly trips / spend (per week; positive = increasing)."""
        def slope(M, w):
            t = -np.arange(w, dtype=float)
            t = t - t.mean()
            y = M[:, :w]
            return ((y - y.mean(axis=1, keepdims=True)) * t).sum(axis=1) / (t ** 2).sum()
        feats["weekly_trips_slope_12w"] = slope(ctx.weekly_trips, 12)
        feats["weekly_trips_slope_26w"] = slope(ctx.weekly_trips, 26)
        feats["weekly_spend_slope_12w"] = slope(ctx.weekly_spend, 12)

    @staticmethod
    def _r4_window_ratios(feats, ctx):
        def rate(column, days):
            return feats[column] / days
        feats["trips_ratio_7_vs_30"] = rate("baskets_count_7d", 7) / (rate("baskets_count_30d", 30) + EPS)
        feats["trips_ratio_30_vs_365"] = rate("baskets_count_30d", 30) / (rate("baskets_count_365d", 365) + EPS)
        feats["days_ratio_14_vs_90"] = rate("shopping_days_14d", 14) / (rate("shopping_days_90d", 90) + EPS)
        feats["spend_ratio_7_vs_30"] = rate("spend_7d", 7) / (rate("spend_30d", 30) + EPS)
        feats["spend_ratio_90_vs_365"] = rate("spend_90d", 90) / (rate("spend_365d", 365) + EPS)
        feats["aov_ratio_30_vs_365"] = _safe_div(feats["avg_basket_spend_30d"].to_numpy(), _aov_365d(feats))

    @staticmethod
    def _r4_gap_distribution(feats, ctx):
        """Distribution of the gaps between distinct shopping days."""
        gp, t0, col = ctx.gaps, ctx.t0, ctx.col
        g_all = gp.groupby("household_key")["gap"]
        g90 = gp[gp["DAY"] > t0 - 90].groupby("household_key")["gap"]
        g365_rows = gp[gp["DAY"] > t0 - 365]
        g365 = g365_rows.groupby("household_key")["gap"]
        g180_rows = gp[gp["DAY"] > t0 - 180]
        feats["gap_p75_life"] = col(g_all.quantile(0.75), None)
        feats["gap_p90_life"] = col(g_all.quantile(0.90), None)
        feats["mean_gap_90d"] = col(g90.mean(), None)
        feats["std_gap_90d"] = col(g90.std(), None)
        feats["median_gap_90d"] = col(g90.median(), None)
        feats["median_gap_365d"] = col(g365.median(), None)
        feats["max_gap_365d"] = np.fmax(col(g365.max(), None), ctx.elapsed)
        feats["gap_skew_life"] = col(g_all.skew(), None)
        feats["n_long_gaps_365d"] = col((g365_rows["gap"] > LONG_GAP_DAYS).groupby(g365_rows["household_key"]).sum(), 0)
        feats["share_gaps_within_h_life"] = col((gp["gap"] <= ctx.H).groupby(gp["household_key"]).mean(), None)
        feats["share_gaps_within_h_180d"] = col((g180_rows["gap"] <= ctx.H).groupby(g180_rows["household_key"]).mean(), None)

    @staticmethod
    def _r4_elapsed_vs_cycle(feats, ctx):
        """Days since the last trip compared with the household's own past gaps."""
        elapsed, n = ctx.elapsed, ctx.n
        feats["elapsed_vs_median_gap_90d"] = _safe_div(elapsed, feats["median_gap_90d"].to_numpy())
        feats["elapsed_vs_p90_gap_life"] = _safe_div(elapsed, feats["gap_p90_life"].to_numpy())
        feats["elapsed_minus_mean_gap_180d"] = elapsed - feats["mean_gap_180d"].to_numpy()
        gi = ctx.gaps["household_key"].map(ctx.idx_of).to_numpy()
        gv = ctx.gaps["gap"].to_numpy()
        e_row = elapsed[gi]
        at_risk = gv > e_row                       # gaps longer than the current absence
        hit = at_risk & (gv <= e_row + ctx.H)      # ... that ended within the next label window
        n_risk = np.bincount(gi, weights=at_risk, minlength=n)
        feats["personal_return_prob_raw"] = _safe_div(np.bincount(gi, weights=hit, minlength=n), n_risk)
        rem = pd.Series(gv[at_risk] - e_row[at_risk]).groupby(gi[at_risk]).median()
        feats["expected_days_to_next_trip"] = rem.reindex(np.arange(n)).to_numpy()
        feats["elapsed_gap_percentile_life"] = _safe_div(np.bincount(gi, weights=gv <= e_row, minlength=n),
                                                         np.bincount(gi, minlength=n))

    @staticmethod
    def _r4_weekday_pattern(feats, ctx):
        """Spread of shopping days over DAY mod 7 (the dataset has no calendar date)."""
        d180 = ctx.window(180).drop_duplicates(["household_key", "DAY"])
        dow = np.zeros((ctx.n, 7))
        np.add.at(dow, (d180["household_key"].map(ctx.idx_of).to_numpy(), d180["DAY"].to_numpy() % 7), 1.0)
        tot = dow.sum(axis=1, keepdims=True)
        pr = np.where(tot > 0, dow / np.where(tot > 0, tot, 1), 0)
        with np.errstate(divide="ignore", invalid="ignore"):
            ent = -(np.where(pr > 0, pr * np.log(pr), 0)).sum(axis=1)
        has_trips = tot[:, 0] > 0
        feats["dow_entropy_180d"] = np.where(has_trips, ent, np.nan)
        feats["top_dow_share_180d"] = np.where(has_trips, pr.max(axis=1), np.nan)

    @staticmethod
    def _r4_basket_more(feats, ctx):
        col = ctx.col
        aov365 = _aov_365d(feats)
        feats["aov_365d"] = aov365
        feats["avg_items_per_basket_30d"] = col(ctx.window(30).groupby("household_key")["basket_items"].mean(), 0)
        feats["avg_items_per_basket_365d"] = col(ctx.window(365).groupby("household_key")["basket_items"].mean(), 0)
        w90 = ctx.window(90)
        feats["std_basket_items_90d"] = col(w90.groupby("household_key")["basket_items"].std(), 0)
        feats["large_basket_ratio_90d"] = col((w90["basket_spend"] >= LARGE_BASKET_USD).groupby(w90["household_key"]).mean(), 0)
        last = ctx.hist.sort_values(["DAY", "BASKET_ID"]).groupby("household_key").last()
        feats["last_basket_spend"] = col(last["basket_spend"], None)
        feats["last_basket_items"] = col(last["basket_items"], None)
        feats["last_basket_vs_avg_spend"] = _safe_div(feats["last_basket_spend"].to_numpy(), aov365)

    def _r4_category_activity(self, feats, ctx):
        cats = [c for c in PRODUCT_CATEGORIES if c != "gas"]
        if self.hh_cat_days is None:
            for c in cats:
                feats[f"category_days_30d_{c}"] = 0.0
            feats["n_categories_30d"] = 0.0
            feats["n_categories_90d"] = 0.0
            return
        cd = self.hh_cat_days
        cd = cd[(cd["DAY"] <= ctx.t0) & (cd["DAY"] > ctx.t0 - 90)]
        cd30 = cd[cd["DAY"] > ctx.t0 - 30]
        cnt = cd30.groupby(["household_key", "category"])["DAY"].nunique().unstack()
        for c in cats:
            feats[f"category_days_30d_{c}"] = ctx.col(cnt[c], 0) if c in cnt.columns else 0.0
        feats["n_categories_30d"] = ctx.col(cd30.groupby("household_key")["category"].nunique(), 0)
        feats["n_categories_90d"] = ctx.col(cd.groupby("household_key")["category"].nunique(), 0)

    def _r4_dept_breadth(self, feats, ctx):
        if self.hh_dept_days is None:
            feats["dept_breadth_30d"] = feats["dept_breadth_365d"] = feats["new_depts_90d"] = 0.0
            return
        t0, col = ctx.t0, ctx.col
        hd = self.hh_dept_days
        hd = hd[(hd["DAY"] <= t0) & (hd["DAY"] > t0 - ctx.L)]
        feats["dept_breadth_30d"] = col(hd[hd["DAY"] > t0 - 30].groupby("household_key")["DEPARTMENT"].nunique(), 0)
        feats["dept_breadth_365d"] = col(hd[hd["DAY"] > t0 - 365].groupby("household_key")["DEPARTMENT"].nunique(), 0)
        recent = hd[hd["DAY"] > t0 - 90][["household_key", "DEPARTMENT"]].drop_duplicates()
        before = hd[hd["DAY"] <= t0 - 90][["household_key", "DEPARTMENT"]].drop_duplicates()
        new = recent.merge(before, how="left", indicator=True)
        new = new[new["_merge"] == "left_only"]
        feats["new_depts_90d"] = col(new.groupby("household_key")["DEPARTMENT"].size(), 0)

    def _r4_price_promo(self, feats, ctx):
        col, t0, L = ctx.col, ctx.t0, ctx.L

        def share(w, num, sign=1.0):
            if num not in w.columns:
                return np.zeros(ctx.n)
            g = w.groupby("household_key")
            return np.nan_to_num(col(sign * g[num].sum(), 0) / col(g["basket_spend"].sum(), np.nan), nan=0.0)

        w30, w365 = ctx.window(30), ctx.window(365)
        feats["discount_share_30d"] = share(w30, "retail_discount", -1.0)
        feats["discount_share_365d"] = share(w365, "retail_discount", -1.0)
        feats["coupon_basket_ratio_365d"] = (col(w365.groupby("household_key")["used_coupon"].mean(), 0)
                                             if "used_coupon" in ctx.hist.columns else 0.0)
        feats["private_label_share_365d"] = share(w365, "private_spend")
        feats["perishable_spend_ratio_30d"] = share(w30, "perishable_spend")
        if "is_gas_only" in ctx.hist.columns:
            gas = ctx.hist[ctx.hist["is_gas_only"].astype(bool)]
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

    def _r4_campaigns(self, feats, ctx):
        """Campaign types received / active at t0 and days covered by a campaign (schedules are known in advance)."""
        if self.campaigns is None or self.campaigns.empty:
            for c in ["type_b_campaigns_received_total", "type_c_campaigns_received_total", "active_type_a",
                      "active_type_b", "active_type_c", "campaign_days_covered_90d"]:
                feats[c] = 0
            return
        t0, n, W = ctx.t0, ctx.n, CAMPAIGN_COVERAGE_DAYS
        camp = self.campaigns[self.campaigns["START_DAY"] <= t0]
        desc_col = next((c for c in camp.columns if c.startswith("DESCRIPTION")), None)
        active = camp[camp["END_DAY"] >= t0]
        for t in ["A", "B", "C"]:
            sub = camp[camp[desc_col] == f"Type{t}"] if desc_col else camp.iloc[:0]
            if t != "A":
                feats[f"type_{t.lower()}_campaigns_received_total"] = ctx.col(sub.groupby("household_key")["CAMPAIGN"].nunique(), 0)
            act = active[active[desc_col] == f"Type{t}"] if desc_col else active.iloc[:0]
            feats[f"active_type_{t.lower()}"] = ctx.hh.isin(set(act["household_key"])).astype(int).to_numpy()
        # day-level coverage of the last W days via a difference array (+1 at start, -1 after end)
        recent = camp[camp["END_DAY"] > t0 - W]
        M = np.zeros((n, W + 2))
        s = np.clip(recent["START_DAY"].to_numpy() - (t0 - W + 1), 0, W)
        e = np.clip(recent["END_DAY"].to_numpy() - (t0 - W + 1), -1, W - 1) + 1
        ci = recent["household_key"].map(ctx.idx_of).to_numpy()
        ok = ~np.isnan(ci.astype(float)) & (e > s)
        np.add.at(M, (ci[ok].astype(int), s[ok]), 1)
        np.add.at(M, (ci[ok].astype(int), e[ok]), -1)
        feats[f"campaign_days_covered_{W}d"] = (M.cumsum(axis=1)[:, :W] > 0).sum(axis=1).astype(float)

    @staticmethod
    def _r4_store_more(feats, ctx):
        col, t0, hist = ctx.col, ctx.t0, ctx.hist
        feats["n_stores_30d"] = col(ctx.window(30).groupby("household_key")["STORE_ID"].nunique(), 0)
        ts = ctx.window(365).groupby(["household_key", "STORE_ID"])["BASKET_ID"].nunique()
        feats["primary_store_trip_share_365d"] = col(ts.groupby("household_key").max() / ts.groupby("household_key").sum(), 0)
        if "primary_store_id" in feats.columns:
            ps = hist["household_key"].map(feats.set_index("household_key")["primary_store_id"]).to_numpy()
            other = hist[hist["STORE_ID"].astype("float64").to_numpy() != ps]
            feats["days_since_last_other_store_trip"] = col(t0 - other.groupby("household_key")["DAY"].max(), ctx.L + 1)
        else:
            feats["days_since_last_other_store_trip"] = ctx.L + 1
        seen = hist[hist["DAY"] <= t0 - 90][["household_key", "STORE_ID"]].drop_duplicates()
        r90 = ctx.window(90)[["household_key", "STORE_ID", "BASKET_ID"]].merge(seen, how="left", indicator=True)
        feats["new_store_trip_share_90d"] = col((r90["_merge"] == "left_only").groupby(r90["household_key"]).mean(), 0)

    @staticmethod
    def _r4_time_more(feats, ctx):
        if "trans_time" not in ctx.hist.columns:
            feats["avg_trip_hour_365d"] = feats["std_trip_hour_365d"] = np.nan
            return
        w365 = ctx.window(365)
        hour = (w365["trans_time"].astype(float) // 100).groupby(w365["household_key"])
        feats["avg_trip_hour_365d"] = ctx.col(hour.mean(), None)
        feats["std_trip_hour_365d"] = ctx.col(hour.std(), None)

    def _r4_tenure(self, feats, ctx):
        """Lifetime spend and the share of weeks with a trip, over the full history up to t0."""
        full = self.baskets[self.baskets["DAY"] <= ctx.t0]
        life_spend = ctx.col(full.groupby("household_key")["basket_spend"].sum(), 0)
        tenure = feats["days_since_first_purchase"].to_numpy()
        feats["lifetime_spend"] = life_spend
        feats["lifetime_spend_per_week"] = np.nan_to_num(_safe_div(life_spend, tenure) * 7.0, nan=0.0)
        fa = full["household_key"].map(ctx.idx_of).to_numpy()
        weeks = (pd.Series((ctx.t0 - full["DAY"].to_numpy()) // 7).groupby(fa).nunique()
                 .reindex(np.arange(ctx.n)).fillna(0).to_numpy())
        feats["active_week_share_lifetime"] = np.nan_to_num(_safe_div(weeks, np.ceil(tenure / 7)), nan=0.0)

    def extract_multi_cutoff_features(self, cutoffs: List[int]) -> pd.DataFrame:
        """Extract and concatenate features across multiple cutoff dates."""
        dfs = []
        for t0 in cutoffs:
            logger.info(f"Extracting Point-in-Time features for cutoff t_0={t0}...")
            dfs.append(self.extract_features_for_cutoff(t0))
        return pd.concat(dfs, ignore_index=True)
