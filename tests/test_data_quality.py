"""
Data Quality, Anti-Leakage, and Model Unit Tests.
Executed with pytest to guarantee rigorous pipeline integrity.
"""
import pytest
import numpy as np
import pandas as pd

from src.features.time_windows import generate_point_in_time_labels
from src.features.feature_builder import PointInTimeFeatureExtractor
from src.models.baselines import HeuristicRecencyBaseline, LogisticRegressionBaseline
from src.evaluation.metrics import compute_propensity_metrics, compute_expected_calibration_error
from src.config.settings import dataset_config, MODELS_DIR

# Integration tests need the raw Dunnhumby CSVs (git-ignored, > 100MB) and/or the
# trained model artifact (git-ignored). They are skipped on a fresh clone.
requires_raw_data = pytest.mark.skipif(
    not dataset_config.transaction_file.exists(),
    reason="Raw Dunnhumby CSVs not found under sample_data/ (git-ignored).",
)
requires_model_artifact = pytest.mark.skipif(
    not (MODELS_DIR / "lightgbm_propensity_model.joblib").exists(),
    reason="Model artifact missing; run `python -m src.pipelines.train_pipeline` first.",
)


@pytest.fixture
def synthetic_baskets():
    """Create a minimal synthetic basket dataframe for deterministic testing."""
    records = []
    # Household 1 shops every 5 days: Day 10, 15, 20, 25, 30, 35
    for d in [10, 15, 20, 25, 30, 35]:
        records.append({
            "household_key": 1,
            "BASKET_ID": 1000 + d,
            "DAY": d,
            "STORE_ID": 1,
            "basket_spend": 50.0,
            "basket_items": 5,
            "has_perishable": True,
            "inter_trip_days": 5.0,
        })
    # Household 2 shops only once on Day 12
    records.append({
        "household_key": 2,
        "BASKET_ID": 2012,
        "DAY": 12,
        "STORE_ID": 2,
        "basket_spend": 100.0,
        "basket_items": 10,
        "has_perishable": False,
        "inter_trip_days": np.nan,
    })
    return pd.DataFrame(records)


def test_target_labeling_logic(synthetic_baskets):
    """
    Verify binary label Y is strictly 1 if a trip occurs in (t0, t0 + delta_t] and 0 otherwise.
    """
    cutoff = 20
    delta_t = 14
    # Future window is (20, 34]:
    # Household 1 shopped on Day 25 and 30 -> Y = 1
    # Household 2 did not shop -> Y = 0
    labels = generate_point_in_time_labels(
        synthetic_baskets,
        cutoff_day=cutoff,
        delta_t=delta_t,
        all_households=[1, 2, 3],
    )
    
    assert len(labels) == 3
    assert labels.loc[labels["household_key"] == 1, "target"].values[0] == 1
    assert labels.loc[labels["household_key"] == 2, "target"].values[0] == 0
    assert labels.loc[labels["household_key"] == 3, "target"].values[0] == 0


def test_zero_future_leakage_in_features(synthetic_baskets):
    """
    Verify that transactions occurring strictly AFTER t0 NEVER leak into features.
    """
    cutoff = 22
    extractor = PointInTimeFeatureExtractor(
        baskets_df=synthetic_baskets,
        lookback_days=30,
    )
    # Override all_households to [1, 2]
    extractor.all_households = pd.DataFrame({"household_key": [1, 2]})

    feats = extractor.extract_features_for_cutoff(t0=cutoff)

    # For Household 1: latest trip up to Day 22 was Day 20.
    # Therefore, days_since_last_basket must be 22 - 20 = 2.
    # Trips on Day 25, 30, 35 must NOT be seen!
    hh1 = feats[feats["household_key"] == 1].iloc[0]
    assert hh1["days_since_last_basket"] == 2

    # Household 1 made trips on Day 10, 15, 20 (3 trips in past 30 days)
    assert hh1["baskets_count_30d"] == 3
    assert hh1["spend_30d"] == 150.0


def test_day_to_week_mapping():
    """DAY -> WEEK_NO mapping verified against transaction_data (DAY 1-5 = week 1, DAY 6 = week 2)."""
    from src.data.loader import day_to_week
    assert [day_to_week(d) for d in [1, 5, 6, 12, 13, 711]] == [1, 1, 2, 2, 3, 102]


@pytest.fixture
def extended_inputs():
    """Synthetic baskets with basket-anatomy columns, plus department-day and causal tables."""
    rows = []
    # Household 1: regular 5-day cycle; Day 15 is a gas-only trip; Day 25 is AFTER the cutoff
    for d, gas, coupon in [(5, False, False), (10, False, True), (15, True, False), (20, False, False), (25, False, True)]:
        rows.append({
            "household_key": 1, "BASKET_ID": 100 + d, "DAY": d, "STORE_ID": 7,
            "basket_spend": 40.0, "basket_items": 4, "has_perishable": not gas,
            "n_departments": 1 if gas else 3, "is_gas_only": gas, "used_coupon": coupon,
            "private_spend": 0.0 if gas else 10.0, "perishable_spend": 0.0 if gas else 20.0,
        })
    # Household 2: irregular gaps (1, 9 days)
    for d in [1, 2, 11]:
        rows.append({
            "household_key": 2, "BASKET_ID": 200 + d, "DAY": d, "STORE_ID": 8,
            "basket_spend": 10.0, "basket_items": 1, "has_perishable": False,
            "n_departments": 1, "is_gas_only": False, "used_coupon": False,
            "private_spend": 0.0, "perishable_spend": 0.0,
        })
    baskets = pd.DataFrame(rows).sort_values(["household_key", "DAY"])
    baskets["inter_trip_days"] = baskets.groupby("household_key")["DAY"].diff()

    dept_days = pd.DataFrame({
        "household_key": [1, 1, 1, 1, 2],
        "DAY": [5, 10, 20, 25, 1],
        "DEPARTMENT": [1, 2, 3, 99, 1],   # department 99 is only bought after the cutoff
    })
    causal = pd.DataFrame({"STORE_ID": [7, 7], "WEEK_NO": [4, 5], "display_items": [111, 999], "mailer_items": [222, 888]})
    redemptions = pd.DataFrame({"household_key": [1, 1], "DAY": [10, 24], "COUPON_UPC": [1, 2]})
    return baskets, dept_days, causal, redemptions


def test_extended_features_values_and_no_leakage(extended_inputs):
    """EDA-driven features must use only DAY <= t0 and compute the documented quantities."""
    baskets, dept_days, causal, redemptions = extended_inputs
    t0 = 22  # week 4
    ex = PointInTimeFeatureExtractor(
        baskets_df=baskets,
        redemptions_df=redemptions,
        lookback_days=30,
        household_dept_days_df=dept_days,
        causal_store_week_df=causal,
        extended_features=True,
    )
    ex.all_households = pd.DataFrame({"household_key": [1, 2]})
    feats = ex.extract_features_for_cutoff(t0).set_index("household_key")
    hh1, hh2 = feats.loc[1], feats.loc[2]

    # Category breadth: departments {1, 2, 3}; department 99 (Day 25) must not leak in
    assert hh1["dept_breadth_90d"] == 3
    assert hh1["avg_departments_per_basket_90d"] == pytest.approx((3 + 3 + 1 + 3) / 4)
    # Gas-only trips: 1 of 4 historical trips; non-gas trips in 30d = 3
    assert hh1["gas_only_trip_ratio_90d"] == pytest.approx(0.25)
    assert hh1["non_gas_baskets_count_30d"] == 3
    # Regularity: gaps (5, 5, 5) -> CV 0; household 2 gaps (1, 9) -> CV = std/mean
    assert hh1["cv_inter_trip"] == pytest.approx(0.0)
    assert hh2["cv_inter_trip"] == pytest.approx(np.std([1, 9], ddof=1) / 5.0)
    # Basket mix over 4 trips with total spend 160
    assert hh1["private_label_share_90d"] == pytest.approx(30.0 / 160.0)
    assert hh1["perishable_spend_ratio_90d"] == pytest.approx(60.0 / 160.0)
    # Coupons: 1 of 4 historical baskets; last redemption on Day 10 (Day 24 is in the future)
    assert hh1["coupon_basket_ratio_90d"] == pytest.approx(0.25)
    assert hh1["days_since_last_coupon_redemption"] == 12
    # Causal: primary store 7, week containing t0 (week 4), never week 5
    assert hh1["primary_store_display_items"] == 111
    assert hh1["primary_store_mailer_items"] == 222


def test_round3_features_values_and_no_leakage(extended_inputs):
    """Round-3 candidate features (category, gaps, windows, store, coupons) use only DAY <= t0."""
    baskets, dept_days, causal, redemptions = extended_inputs
    cat_days = pd.DataFrame({
        "household_key": [1, 1, 1, 1, 1],
        "DAY": [5, 10, 15, 20, 25],
        "category": ["produce", "dairy_eggs", "gas", "produce", "produce"],  # Day 25 is after the cutoff
        "spend": [10.0, 5.0, 40.0, 15.0, 99.0],
    })
    t0 = 22
    ex = PointInTimeFeatureExtractor(
        baskets_df=baskets, redemptions_df=redemptions, lookback_days=30,
        household_dept_days_df=dept_days, causal_store_week_df=causal,
        extended_features=True, household_category_days_df=cat_days,
    )
    ex.all_households = pd.DataFrame({"household_key": [1, 2]})
    feats = ex.extract_features_for_cutoff(t0).set_index("household_key")
    hh1, hh2 = feats.loc[1], feats.loc[2]

    # Category recency / share: last produce on Day 20 (not 25); frozen never bought -> lookback + 1
    assert hh1["days_since_last_produce"] == 2
    assert hh1["days_since_last_gas"] == 7
    assert hh1["days_since_last_frozen"] == 31
    assert hh1["spend_share_90d_produce"] == pytest.approx(25.0 / 160.0)
    assert hh1["spend_share_90d_gas"] == pytest.approx(40.0 / 160.0)
    # Gaps: household 1 (5, 5, 5), household 2 (1, 9)
    assert hh1["min_gap_90d"] == 5 and hh1["mean_gap_180d"] == 5 and hh1["second_last_gap"] == 5
    assert hh1["elapsed_vs_max_gap_180d"] == pytest.approx(2 / 5)
    assert hh2["second_last_gap"] == 1 and hh2["mean_gap_180d"] == pytest.approx(5.0)
    # Windows: 7d = Day 20 only; 14d = Days 10, 15, 20 (Day 25 never counted)
    assert hh1["baskets_count_7d"] == 1 and hh1["spend_7d"] == 40.0 and hh1["spend_14d"] == 120.0
    # Store network and coupon history (redemption on Day 24 is in the future)
    assert hh1["n_stores_180d"] == 1 and hh1["primary_store_trip_share_90d"] == 1.0
    assert hh1["days_since_last_primary_store_trip"] == 2
    assert hh1["coupons_redeemed_lifetime"] == 1


def test_extended_features_are_opt_in(synthetic_baskets):
    """Default extractor must produce only the core feature set (no EDA-driven groups)."""
    from src.features.feature_builder import FEATURE_GROUPS
    ex = PointInTimeFeatureExtractor(baskets_df=synthetic_baskets, lookback_days=30)
    ex.all_households = pd.DataFrame({"household_key": [1, 2]})
    feats = ex.extract_features_for_cutoff(t0=22)
    new_cols = {c for g in FEATURE_GROUPS.values() for c in g}
    assert new_cols.isdisjoint(feats.columns)


def test_baseline_models_predict_proba():
    """
    Verify that baseline models output valid probabilities between [0, 1].
    """
    X = pd.DataFrame({
        "urgency_ratio": [0.2, 0.9, 1.5, 3.0],
        "days_since_last_basket": [2, 10, 20, 45],
        "spend_30d": [50.0, 120.0, 0.0, 0.0],
    })
    y = pd.Series([0, 1, 1, 0])

    heur = HeuristicRecencyBaseline()
    heur.fit(X, y)
    probs_heur = heur.predict_proba(X)
    assert probs_heur.shape == (4, 2)
    assert np.all(probs_heur >= 0.0) and np.all(probs_heur <= 1.0)
    assert np.allclose(probs_heur.sum(axis=1), 1.0)
    # Households further behind their own cycle (higher urgency) are LESS likely to return
    assert probs_heur[0, 1] > probs_heur[3, 1]
    assert probs_heur[0, 1] > 0.5 > probs_heur[3, 1]

    lr = LogisticRegressionBaseline()
    lr.fit(X, y)
    probs_lr = lr.predict_proba(X)
    assert probs_lr.shape == (4, 2)
    assert np.all(probs_lr >= 0.0) and np.all(probs_lr <= 1.0)


def test_cadence_uses_distinct_shopping_days_and_no_history_is_overdue():
    """
    Regression test: same-day repeat baskets must not create 0-day cycles, and a
    household with no history must read as overdue (urgency >> 1), not 'on rhythm'.
    """
    from src.data.loader import add_shopping_day_gaps

    rows = []
    # Household 1 shops every 4 days, with TWO baskets on each shopping day
    for d in [2, 6, 10, 14, 18]:
        for k in range(2):
            rows.append({"household_key": 1, "BASKET_ID": d * 10 + k, "DAY": d, "STORE_ID": 1,
                         "basket_spend": 20.0, "basket_items": 2, "has_perishable": True})
    baskets = pd.DataFrame(rows).sort_values(["household_key", "DAY"]).reset_index(drop=True)
    baskets["inter_trip_days"] = baskets.groupby("household_key")["DAY"].diff()
    baskets["inter_shopping_day_gap"] = add_shopping_day_gaps(baskets)

    # Basket-level gaps contain zeros; day-level gaps are all 4
    assert (baskets["inter_trip_days"] == 0).sum() == 5
    assert baskets["inter_shopping_day_gap"].dropna().tolist() == [4.0, 4.0, 4.0, 4.0]

    ex = PointInTimeFeatureExtractor(baskets_df=baskets, lookback_days=30)
    ex.all_households = pd.DataFrame({"household_key": [1, 2]})   # household 2 has no history
    feats = ex.extract_features_for_cutoff(t0=20).set_index("household_key")

    assert feats.loc[1, "median_inter_trip"] == 4.0
    assert feats.loc[1, "urgency_ratio"] == pytest.approx(2 / 4)
    # No history: 31 days since "last trip" measured against the population cycle (4 days)
    assert feats.loc[2, "urgency_ratio"] == pytest.approx(31 / 4)
    heur = HeuristicRecencyBaseline().predict_proba(feats.reset_index())[:, 1]
    assert heur[1] < 0.01 < 0.5 < heur[0]


def test_feature_windows_span_exactly_n_days():
    """A 'Nd' window covers t0-N < DAY <= t0 (N days), consistently across feature groups."""
    rows = [{"household_key": 1, "BASKET_ID": d, "DAY": d, "STORE_ID": 1, "basket_spend": 1.0,
             "basket_items": 1, "has_perishable": False, "inter_trip_days": np.nan} for d in [70, 71, 100]]
    ex = PointInTimeFeatureExtractor(baskets_df=pd.DataFrame(rows), lookback_days=180)
    ex.all_households = pd.DataFrame({"household_key": [1]})
    f = ex.extract_features_for_cutoff(t0=100).iloc[0]
    # Day 70 is exactly 30 days before t0 -> outside the 30-day window; Day 71 is inside
    assert f["baskets_count_30d"] == 2


def test_ece_counts_probability_one():
    """Predictions equal to 1.0 must fall in the last bin, not be dropped."""
    y = np.array([1, 0])
    p = np.array([1.0, 1.0])
    assert compute_expected_calibration_error(y, p) == pytest.approx(0.5)


def test_evaluation_metrics_bounds():
    """
    Verify that all metrics are computed within theoretical mathematical bounds.
    """
    y_true = np.array([1, 0, 1, 1, 0, 0, 1, 0, 1, 0])
    y_prob = np.array([0.9, 0.1, 0.8, 0.7, 0.2, 0.3, 0.85, 0.15, 0.65, 0.25])

    metrics = compute_propensity_metrics(y_true, y_prob)
    assert 0.0 <= metrics["pr_auc"] <= 1.0
    assert 0.0 <= metrics["roc_auc"] <= 1.0
    assert 0.0 <= metrics["brier_score"] <= 1.0
    assert 0.0 <= metrics["ece"] <= 1.0
    assert metrics["top_decile_lift"] > 1.0


def test_bootstrap_ci_and_paired_test():
    """CI must contain the point estimate; a clearly better model must be detected, identical ones not."""
    from src.evaluation.statistics import METRICS, bootstrap_ci, paired_bootstrap_test

    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    good = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 2000), 0, 1)   # informative
    noise = rng.uniform(0, 1, 2000)                                # uninformative

    ci = bootstrap_ci(y, good, METRICS["roc_auc"], n_boot=300)
    assert ci["ci_low"] <= ci["estimate"] <= ci["ci_high"]
    assert ci["ci_low"] > 0.8

    better = paired_bootstrap_test(y, good, noise, METRICS["roc_auc"], n_boot=300)
    assert better["diff"] > 0.3 and better["ci_low"] > 0 and better["p_value"] < 0.01

    same = paired_bootstrap_test(y, good, good, METRICS["roc_auc"], n_boot=300)
    assert same["diff"] == 0 and same["p_value"] == 1.0

    # Brier skill score: base-rate forecast has zero skill, perfect forecast has skill 1
    bss = METRICS["brier_skill_score"]
    assert bss(y, np.full(len(y), y.mean())) == pytest.approx(0.0)
    assert bss(y, y.astype(float)) == pytest.approx(1.0)


def test_frequency_rate_baseline_lookup():
    """Frequency rule returns the training purchase rate of the matching trip count, prior for unseen counts."""
    from src.models.baselines import FrequencyRateBaseline

    X = pd.DataFrame({"baskets_count_60d": [0, 0, 5, 5, 5, 5]})
    y = pd.Series([0, 1, 1, 1, 1, 0])
    m = FrequencyRateBaseline().fit(X, y)
    p = m.predict_proba(pd.DataFrame({"baskets_count_60d": [0, 5, 99]}))[:, 1]
    assert p[0] == pytest.approx(0.5)
    assert p[1] == pytest.approx(0.75)
    assert p[2] == pytest.approx(y.mean())   # 99 is capped to 40, unseen -> prior


def test_feature_categories_cover_every_group_once():
    """The deck's plain-language categories partition the 200 features: every group in exactly one category."""
    from src.features.feature_builder import ALL_GROUPS
    from src.features.labels import FEATURE_CATEGORIES_VI

    used = [g for groups in FEATURE_CATEGORIES_VI.values() for g in groups]
    assert sorted(used) == sorted(ALL_GROUPS)
    assert sum(len(ALL_GROUPS[g]) for g in used) == 254


def test_base_rate_and_persistence_baselines():
    """Base rate gives everyone the training rate; persistence splits on a trip in the last label window."""
    from src.config.settings import time_config
    from src.models.baselines import BaseRateBaseline, PersistenceBaseline

    H = time_config.prediction_window_days
    X = pd.DataFrame({"days_since_last_basket": [0, H - 1, H, 40, 2, 100]})
    y = pd.Series([1, 1, 0, 0, 1, 1])
    p = BaseRateBaseline().fit(X, y).predict_proba(X)[:, 1]
    assert np.allclose(p, y.mean())
    m = PersistenceBaseline().fit(X, y)
    # shopped in (t0 - H, t0]  <=>  days_since_last_basket < H: rows 0, 1, 4 -> rate 1.0; others 1/3
    assert m.rates_ == (pytest.approx(1 / 3), pytest.approx(1.0))
    q = m.predict_proba(pd.DataFrame({"days_since_last_basket": [H - 1, H]}))[:, 1]
    assert q[0] == pytest.approx(1.0) and q[1] == pytest.approx(1 / 3)


def test_logistic_regression_one_hot_categoricals():
    """LR must use categorical features via one-hot and tolerate unseen levels at predict time."""
    from src.models.baselines import LogisticRegressionBaseline

    X = pd.DataFrame({
        "x": [0.1, 0.2, 0.8, 0.9, 0.15, 0.85],
        "seg": pd.Categorical(["A", "A", "B", "B", "A", "B"]),
    })
    y = pd.Series([0, 0, 1, 1, 0, 1])
    lr = LogisticRegressionBaseline().fit(X, y)
    assert lr.categorical_features_ == ["seg"] and lr.numeric_features_ == ["x"]
    X_new = pd.DataFrame({"x": [0.5], "seg": pd.Categorical(["UNSEEN"])})
    p = lr.predict_proba(X_new)
    assert p.shape == (1, 2) and np.allclose(p.sum(axis=1), 1.0)


def test_backtest_folds_have_no_label_overlap():
    """Every train/val label window of a backtest fold must end strictly before its test cutoff."""
    from src.config.settings import time_config
    from src.features.time_windows import fold_cutoffs
    from src.pipelines.backtest import TEST_CUTOFFS
    assert max(TEST_CUTOFFS) < min(time_config.test_cutoffs), "Backtest folds must stay before the OOT test period"

    delta = time_config.prediction_window_days
    for T in TEST_CUTOFFS:
        train, val = fold_cutoffs(T)
        # label windows end no later than the next set's first cutoff (history there, never its labels)
        assert max(train) + delta <= min(val)
        assert max(val) + delta <= T
        assert len(train) >= 8


# ==============================================================================
# REAL DATA QUALITY CONTRACTS & INVARIANTS (DATA-QUALITY-FRAMEWORKS)
# ==============================================================================

@pytest.mark.integration
@requires_raw_data
def test_data_loader_cleansing_and_contracts():
    """
    Data Contract Test:
    1. Positive basket spend only (non-positive trips filtered out).
    2. Coupon mappings are 100% unique (exact duplicates eliminated).
    3. Exactly 2,500 unique households are preserved across study.
    """
    from src.data.loader import DataLoader, load_coupons

    # 1. Test coupon deduplication contract
    coupons, redemptions = load_coupons()
    assert len(coupons) == 119_384, f"Expected 119,384 unique coupons, got {len(coupons)}"
    assert coupons.duplicated().sum() == 0, "Coupons table must have 0 duplicate rows"
    assert len(redemptions) == 2_318, f"Expected 2,318 redemption events, got {len(redemptions)}"

    # 2. Test transactions & basket cleansing contract
    data = DataLoader.load_all()
    trans = data["transactions"]
    assert trans["household_key"].nunique() == 2_500, "Must contain all 2,500 households"

    baskets = DataLoader.build_trip_level_baskets(trans, data["products"])
    assert len(baskets) == 275_542, f"Expected 275,542 commercial baskets, got {len(baskets)}"
    assert (baskets["basket_spend"] <= 0).sum() == 0, "No basket with spend <= 0 is allowed"
    assert baskets["household_key"].nunique() == 2_500, "All 2,500 households must be preserved in baskets"


@pytest.mark.integration
@requires_raw_data
def test_demographics_unknown_imputation_contract():
    """
    Verify that 100% of the 2,500 households are retained in feature extraction,
    with missing demographics (68% of households) properly imputed as 'UNKNOWN'.
    """
    from src.data.loader import DataLoader
    from src.features.feature_builder import PointInTimeFeatureExtractor

    data = DataLoader.load_all()
    baskets = DataLoader.build_trip_level_baskets(data["transactions"], data["products"])

    extractor = PointInTimeFeatureExtractor(
        baskets_df=baskets,
        demographics_df=data["demographics"],
        lookback_days=180,
    )

    feats = extractor.extract_features_for_cutoff(t0=200)

    # Invariant 1: Exactly 2,500 rows
    assert len(feats) == 2_500, f"Expected 2,500 households in feature matrix, got {len(feats)}"

    # Invariant 2: Zero NaNs in demographic categorical features
    demo_cols = ["classification_1", "classification_2", "classification_3", "HOMEOWNER_DESC", "classification_4", "classification_5", "KID_CATEGORY_DESC"]
    for col in demo_cols:
        assert col in feats.columns
        assert feats[col].isna().sum() == 0, f"Column {col} must not contain NaNs"
        # Over 60% of households should be 'UNKNOWN'
        unknown_pct = (feats[col] == "UNKNOWN").mean() * 100
        assert 60.0 <= unknown_pct <= 75.0, f"Column {col} expected ~68% UNKNOWN, got {unknown_pct:.1f}%"


@pytest.mark.integration
@requires_raw_data
def test_all_features_invariant_to_future_data():
    """
    Strongest leakage check: features at t0 computed from the full dataset must be
    IDENTICAL to features computed from data truncated at t0 -- for every core and
    research feature group (200 features). Campaign schedules are known in advance and kept whole.
    """
    from src.data.loader import DataLoader, build_household_category_days, build_household_department_days

    data = DataLoader.load_all()
    t0 = 400
    trans = data["transactions"]
    full_b = DataLoader.build_trip_level_baskets(trans.copy(), data["products"])
    past_trans = trans[trans["DAY"] <= t0].copy()
    past_b = DataLoader.build_trip_level_baskets(past_trans, data["products"])
    camp = data["campaigns"].merge(data["campaign_desc"], on="CAMPAIGN", how="inner")
    causal = DataLoader.load_causal_store_week()

    def features(baskets, transactions, redemptions):
        ex = PointInTimeFeatureExtractor(
            baskets_df=baskets, campaigns_df=camp, redemptions_df=redemptions,
            demographics_df=data["demographics"],
            household_dept_days_df=build_household_department_days(transactions, data["products"]),
            causal_store_week_df=causal, extended_features=True,
            household_category_days_df=build_household_category_days(transactions, data["products"]),
        )
        return ex.extract_features_for_cutoff(t0)

    red = data["redemptions"]
    f_full = features(full_b, trans, red)
    f_past = features(past_b, past_trans, red[red["DAY"] <= t0])
    assert list(f_full.columns) == list(f_past.columns)
    assert len(f_full.columns) == 256  # household_key, cutoff_day + 254 features (27 core + 227 research)
    pd.testing.assert_frame_equal(f_full, f_past, check_dtype=False, check_categorical=False)


@pytest.mark.integration
@requires_raw_data
def test_eda_slide_statistics_are_computed_from_data():
    """
    Locks the EDA numbers quoted on the slides / README to what the raw data gives
    (they were previously hard-coded, and several had drifted from the data).
    """
    from src.reporting import eda_stats as es

    d = es.EDAData.load()
    assert es.base_rate(d) == pytest.approx(53.36, abs=0.01)

    reg = es.regularity_tiers(d)
    assert reg.loc["Đều đặn", "p"] == pytest.approx(73.6, abs=0.05)
    assert reg.loc["Thất thường", "p"] == pytest.approx(49.3, abs=0.05)
    assert int(reg["n"].sum()) == 2434

    unk = es.known_vs_unknown_demographics(d)
    assert unk.loc["UNKNOWN", "p"] == pytest.approx(41.9, abs=0.05)
    assert unk.loc["Có nhân khẩu học", "p"] == pytest.approx(77.7, abs=0.05)

    gas = es.gas_baskets(d)
    assert (gas["gas_baskets"], gas["gas_only"]) == (22056, 21134)

    cs = es.cross_sell_pairs(d).set_index("to")
    assert cs.loc["PASTA SAUCE", "attach_pct"] == pytest.approx(45.8, abs=0.05)
    assert cs.loc["LUNCHMEAT", "attach_pct"] == pytest.approx(24.4, abs=0.05)
    assert cs.loc["PAPER TOWELS", "lift"] == pytest.approx(7.45, abs=0.01)

    wh = es.within_household_coupon(d)
    assert wh["households"] == 1856
    assert wh["coupon_mean"] == pytest.approx(63.43, abs=0.01)
    assert wh["no_coupon_mean"] == pytest.approx(31.09, abs=0.01)

    camp = es.campaign_by_type(d)
    assert camp.loc["Không có chiến dịch", "p"] == pytest.approx(44.4, abs=0.05)
    assert camp.loc["Loại A", "p"] == pytest.approx(72.0, abs=0.05)

    phases = es.panel_phases(d)
    assert phases["active_hh"].round().tolist() == [390, 1156, 1322]

    # Fresh-food definition slide: one definition shared by EDA and the model
    fresh = es.perishable_definition(d)
    assert fresh["fresh_revenue_pct"] == pytest.approx(34.8, abs=0.05)
    assert fresh["baskets_with_fresh_pct"] == pytest.approx(64.1, abs=0.05)
    assert int(fresh["groups"]["fresh"].sum()) == 7

    # RFM slide: segment sizes, revenue shares and the R-F-M profile shown on the slide
    rfm = es.rfm_segments(d)
    assert rfm["households"].sum() == 2500
    assert rfm.loc["VIP", "households"] == 541
    assert rfm.loc["VIP", "revenue_pct"] == pytest.approx(54.3, abs=0.05)
    assert rfm.loc["VIP", ["R_median", "F_median"]].tolist() == [2, 199]
    assert rfm.loc["Nguy cơ rời bỏ", "households"] == 52
    assert rfm.loc["Nguy cơ rời bỏ", "M_total"] == pytest.approx(243_592, abs=1)
    assert rfm.loc["Nguy cơ rời bỏ", "R_median"] == 60
    grid = es.rfm_grid(d)
    assert grid["households"].sum() == 2500
    top = grid[(grid["R_bin"] == "0–14") & (grid["F_bin"] == "≥ 80")].iloc[0]
    assert top["households"] == 1079
    assert top["revenue_pct"] == pytest.approx(72.6, abs=0.05)
    assert top["segments"] == {"VIP": 541, "Khách thân thiết": 538}


@pytest.mark.integration
@requires_model_artifact
def test_model_artifact_load_and_predict():
    """
    Verify that the trained production LightGBM model artifact loads cleanly
    and outputs valid probabilities with the expected feature schema.
    """
    from src.models.trainer import LightGBMPropensityModel

    model_path = MODELS_DIR / "lightgbm_propensity_model.joblib"

    model = LightGBMPropensityModel.load(model_path)
    assert model.model is not None, "Loaded artifact must contain a fitted booster"
    from src.features.production import SELECTED_FEATURES
    assert model.feature_names_ == SELECTED_FEATURES, "Model must use the selected production features"
    assert "primary_store_id" not in model.feature_names_, "Store ID must not be a model feature"
