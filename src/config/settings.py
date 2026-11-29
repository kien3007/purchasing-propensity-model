"""
Project Configuration and Global Settings
Purchase Propensity Model on Dunnhumby The Complete Journey Dataset
"""
from pathlib import Path
from dataclasses import dataclass, field
from typing import List

# Base Project Paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DATA_DIR = PROJECT_ROOT / "sample_data" / "dunnhumby_The-Complete-Journey" / "dunnhumby_The-Complete-Journey CSV"
OUTPUT_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "docs" / "reports"

# Ensure directories exist
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODELS_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class DatasetConfig:
    """Settings for raw Dunnhumby dataset files and column mappings."""
    transaction_file: Path = DATA_DIR / "transaction_data.csv"
    product_file: Path = DATA_DIR / "product.csv"
    demographic_file: Path = DATA_DIR / "hh_demographic.csv"
    causal_file: Path = DATA_DIR / "causal_data.csv"
    campaign_desc_file: Path = DATA_DIR / "campaign_desc.csv"
    campaign_table_file: Path = DATA_DIR / "campaign_table.csv"
    coupon_file: Path = DATA_DIR / "coupon.csv"
    coupon_redempt_file: Path = DATA_DIR / "coupon_redempt.csv"

    # Fresh food (perishables): short shelf life (days to ~2 weeks), must be bought again often.
    # 1) Whole departments that are fresh by nature.
    perishable_departments: List[str] = field(default_factory=lambda: [
        "PRODUCE", "MEAT", "MEAT-PCKGD", "SEAFOOD", "SEAFOOD-PCKGD", "DELI", "PASTRY", "SALAD BAR"
    ])
    # 2) Dairy, eggs and bread have no department of their own: they sit inside GROCERY.
    #    Frozen, canned and shelf-stable groceries are NOT perishable.
    perishable_grocery_commodities: List[str] = field(default_factory=lambda: [
        "FLUID MILK PRODUCTS", "MILK BY-PRODUCTS", "CHEESE", "YOGURT", "BUTTER", "MISC. DAIRY", "EGGS",
        "BAKED BREAD/BUNS/ROLLS", "BAKED SWEET GOODS"
    ])


@dataclass
class TimeWindowConfig:
    """Point-in-Time Sliding Window Configuration."""
    # Length of the historical observation window in days (W_obs): the FULL history up to t0.
    # The data starts on day 1 and ends on day 711, so 711 days always reaches back to day 1.
    # Features named "_Nd" still use their own fixed N-day window inside this history.
    # (Compared with 90 / 180 / 365 days in src/experiments/window_design.py.)
    observation_window_days: int = 711

    # Prediction window length in days (Delta_t): will the household shop in the next 7 days?
    prediction_window_days: int = 7

    # Temporal Sliding Cutoff Anchors (t_0)
    # Dataset spans Day 1 to Day 711
    # Spacing between consecutive cutoffs = the prediction window (7 days):
    # label windows (t0, t0 + 7] tile the timeline exactly -- every day is a label day once,
    # no two label windows overlap and none is skipped.
    cutoff_spacing_days: int = 7

    # Train Cutoffs: 43 sliding points 200, 207, ..., 494 (every `cutoff_spacing_days` days)
    train_cutoffs: List[int] = field(default_factory=lambda: list(range(200, 494 + 1, 7)))

    # Validation Cutoffs (early stopping, model/feature selection): 14 points 501, 508, ..., 592
    val_cutoffs: List[int] = field(default_factory=lambda: list(range(501, 592 + 1, 7)))

    # Out-of-Time Test Cutoffs: 16 points 599, 606, ..., 704 (labels end on day 711, the last day)
    test_cutoffs: List[int] = field(default_factory=lambda: list(range(599, 704 + 1, 7)))

    # All three sets lie on one 7-day grid: every day 201..711 is a label day exactly once.
    # A set's last label window ends ON the next set's first cutoff (e.g. train 494 -> (494, 501]),
    # i.e. it is already history for that cutoff; it never reaches into the next set's labels.


@dataclass
class ModelConfig:
    """
    LightGBM and Logistic Regression parameters, chosen on the validation cutoffs only
    (src/experiments/model_development.py; the OOT test cutoffs are never used).

    LightGBM: best of 32 configurations on the 186 selected features (30 random + the previous shallow
    configuration + library defaults). The search is flat: validation ROC-AUC 0.8418-0.8428; this
    configuration 0.8428, previous shallow configuration (max_depth=3, num_leaves=8, min_child_samples=400,
    learning_rate=0.03, subsample=0.7, colsample_bytree=0.95) 0.8425.
    Logistic Regression: C grid 0.001..3; C = 0.001 is best (0.8397 vs 0.8394 at C = 1).
    """
    random_state: int = 42
    n_estimators: int = 1000
    early_stopping_rounds: int = 50
    learning_rate: float = 0.013135003970390932
    max_depth: int = 6
    # value found by the search; max_depth = 6 already caps every tree at 2**6 = 64 leaves, so it never binds
    num_leaves: int = 127
    min_child_samples: int = 100
    subsample: float = 0.7351644902028533
    # LightGBM ignores `subsample` unless bagging frequency > 0
    subsample_freq: int = 1
    colsample_bytree: float = 0.6349714003168967
    scale_pos_weight: float = 1.0
    logistic_C: float = 0.001


# Default instances
dataset_config = DatasetConfig()
time_config = TimeWindowConfig()
model_config = ModelConfig()

