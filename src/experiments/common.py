"""Shared helpers for the experiments."""
import logging
import sys

import pandas as pd

from src.config.settings import REPORTS_DIR, time_config
from src.data.loader import (DataLoader, build_household_category_days,
                             build_household_department_days)
from src.features.feature_builder import FEATURE_GROUPS, PointInTimeFeatureExtractor
from src.features.time_windows import generate_point_in_time_labels

EXP_DIR = REPORTS_DIR / "experiments"
RESEARCH_COLS = [c for g in FEATURE_GROUPS.values() for c in g]

# LightGBM defaults before the shallow-tree change (kept for the comparison experiment)
PREVIOUS_LGB_PARAMS = dict(learning_rate=0.03, max_depth=6, num_leaves=31, min_child_samples=20,
                           subsample=0.8, colsample_bytree=0.8)


def setup_logging():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout)])
    for noisy in ["src.data.loader", "src.features.time_windows", "src.models.trainer", "src.models.baselines"]:
        logging.getLogger(noisy).setLevel(logging.WARNING)


class Dataset:
    """Loads the data once and caches (features + label) per (cutoff, horizon)."""

    def __init__(self, extended: bool = False, lookback_days: int = time_config.observation_window_days):
        raw = DataLoader.load_all()
        self.baskets = DataLoader.build_trip_level_baskets(raw["transactions"], raw["products"])
        campaigns = raw["campaigns"].merge(raw["campaign_desc"], on="CAMPAIGN", how="inner")
        extra = {}
        if extended:  # every research group needs its side tables
            extra = dict(household_dept_days_df=build_household_department_days(raw["transactions"], raw["products"]),
                         causal_store_week_df=DataLoader.load_causal_store_week(),
                         household_category_days_df=build_household_category_days(raw["transactions"], raw["products"]))
        self.extractor = PointInTimeFeatureExtractor(self.baskets, campaigns, raw["redemptions"], raw["demographics"],
                                                     lookback_days=lookback_days,
                                                     extended_features=extended, **extra)
        self._cache = {}

    def build(self, cutoffs, horizon: int = None):
        horizon = horizon or time_config.prediction_window_days
        """Features + labels for the given cutoffs. Horizon-dependent research features use `horizon`."""
        original = time_config.prediction_window_days
        time_config.prediction_window_days = horizon
        try:
            parts = []
            for t0 in cutoffs:
                key = (t0, horizon)
                if key not in self._cache:
                    f = self.extractor.extract_features_for_cutoff(t0)
                    lab = generate_point_in_time_labels(self.baskets, t0, delta_t=horizon)
                    self._cache[key] = f.merge(lab[["household_key", "target"]], on="household_key")
                parts.append(self._cache[key])
        finally:
            time_config.prediction_window_days = original
        df = pd.concat(parts, ignore_index=True)
        first = self._cache[(cutoffs[0], horizon)]
        for c in df.columns:
            if first[c].dtype.name == "category":
                df[c] = df[c].astype(str).astype("category")
        return df.drop(columns=["household_key", "cutoff_day", "target"]), df["target"]


def core_columns(X: pd.DataFrame):
    return [c for c in X.columns if c not in RESEARCH_COLS]


def categorical(X: pd.DataFrame, cols):
    return [c for c in cols if X[c].dtype.name == "category"]


def fold_cutoffs(test_cutoff: int, horizon: int = None, spacing: int = None):
    """
    Backtest fold on a grid whose step is the label window: val = T - H, train = 200, ..., T - 2H
    (every `spacing` days, default H). With H = 7 this is the main design (val T-7, train ... T-14).
    """
    H = horizon or time_config.prediction_window_days
    spacing = spacing or H
    train = list(range(200, test_cutoff - 2 * H + 1, spacing))
    val = [test_cutoff - H]
    assert max(train) + H <= min(val) and max(val) + H <= test_cutoff
    return train, val


def md_table(df: pd.DataFrame, index: bool = False, digits: int = 4) -> str:
    """Minimal markdown table (avoids an extra dependency on `tabulate`)."""
    d = df.reset_index() if index else df

    def fmt(v):
        return f"{v:.{digits}f}" if isinstance(v, float) else str(v)

    head = "| " + " | ".join(map(str, d.columns)) + " |"
    sep = "| " + " | ".join("---" for _ in d.columns) + " |"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def save(df: pd.DataFrame, name: str, title: str, notes: str = "") -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(EXP_DIR / f"{name}.csv", index=False)
    md = f"# {title}\n\n{notes}\n\n" + md_table(df) + "\n"
    (EXP_DIR / f"{name}.md").write_text(md, encoding="utf-8")
    logging.getLogger("experiments").info(f"Saved {EXP_DIR / name}.csv/.md")
