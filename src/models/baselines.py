"""
Baseline Models for Purchase Propensity Benchmarking.
Ladder from simplest to strongest:
0. Base rate (no skill: the training purchase rate for everyone)
1. Persistence ("same as last week": shopped in the last label window or not)
2. Heuristic On-Rhythm Rule (Urgency Ratio)
3. Naive Frequency-Rate Lookup (purchase rate by baskets_count_60d)
4. Classical Regularized Logistic Regression (Linear Benchmark, numeric + one-hot categoricals)
"""
import numpy as np
import pandas as pd
from typing import Optional, List
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import logging

logger = logging.getLogger(__name__)


class BaseRateBaseline:
    """
    No-skill reference: every household gets the training-set purchase rate.
    ROC-AUC = 0.5 and Brier Skill Score = 0 by construction (up to the base-rate shift between train and test);
    it is the zero point of the Brier Skill Score.
    """
    def __init__(self):
        self.rate_: float = 0.5

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.rate_ = float(np.mean(y))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.full(len(X), self.rate_)
        return np.column_stack([1.0 - p, p])


class PersistenceBaseline:
    """
    "Same as last week": a household that shopped in the last `window` days (one label window,
    (t0 - window, t0]) is expected to shop again in the next window. The score is the training-set
    purchase rate of each of the two groups, so the probabilities are calibrated; the ranking has
    only two levels. Uses `days_since_last_basket` (days from the last trip to t0).
    """
    def __init__(self, window: Optional[int] = None):
        from src.config.settings import time_config
        self.window = window or time_config.prediction_window_days
        self.rates_ = (0.5, 0.5)

    def _shopped(self, X: pd.DataFrame) -> np.ndarray:
        return (X["days_since_last_basket"].to_numpy() < self.window)

    def fit(self, X: pd.DataFrame, y: pd.Series):
        s, y = self._shopped(X), np.asarray(y)
        prior = float(y.mean())
        self.rates_ = (float(y[~s].mean()) if (~s).any() else prior, float(y[s].mean()) if s.any() else prior)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        p = np.where(self._shopped(X), self.rates_[1], self.rates_[0])
        return np.column_stack([1.0 - p, p])


class HeuristicRecencyBaseline:
    """
    Retail Heuristic Baseline (checklist 4.1):
    A household is expected to return while it is still "on rhythm", i.e.
    days_since_last_basket <= median_inter_trip_days * tolerance.

    Formula (soft version of that rule, so ranking metrics are defined):
        urgency_ratio = recency / median_cadence
        score = 1 / (1 + exp(k * (urgency_ratio - tolerance)))

    Propensity DECREASES as a household falls further behind its own cycle.
    EDA confirms this direction: households absent > 30 days return at ~17%,
    versus ~96% for households that shopped 2-3 days ago.
    """
    def __init__(self, k: float = 1.5, tolerance: float = 1.2):
        self.k = k
        self.tolerance = tolerance

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        """No parameters to train for heuristic; conforms to scikit-learn API."""
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Generate propensity scores from urgency_ratio (a fixed sigmoid, not calibrated).
        """
        if "urgency_ratio" in X.columns:
            urgency = X["urgency_ratio"].fillna(1.0).values
        elif "days_since_last_basket" in X.columns and "avg_days_between_baskets" in X.columns:
            recency = X["days_since_last_basket"].values
            cadence = X["avg_days_between_baskets"].replace(0, np.nan).fillna(14.0).values
            urgency = recency / cadence
        else:
            urgency = np.ones(len(X))

        # Decreasing sigmoid centred at the tolerance threshold:
        # on-rhythm households (urgency < tolerance) -> propensity > 0.5,
        # lapsing households (urgency >> tolerance) -> propensity -> 0.
        z = -self.k * (urgency - self.tolerance)
        prob_1 = 1.0 / (1.0 + np.exp(-np.clip(z, -10, 10)))
        prob_0 = 1.0 - prob_1
        return np.column_stack([prob_0, prob_1])

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


class FrequencyRateBaseline:
    """
    Naive reference rule: P(Y=1) is the empirical purchase rate observed in the
    training set for households with the same recent trip count
    (default: baskets_count_60d, capped at `cap`).

    It answers "how far does a lookup table on one frequency feature get us?",
    which bounds how much the multivariate models really add.
    """
    def __init__(self, feature: str = "baskets_count_60d", cap: int = 40):
        self.feature = feature
        self.cap = cap
        self.table_: Optional[pd.Series] = None
        self.prior_: float = 0.5

    def fit(self, X: pd.DataFrame, y: pd.Series):
        k = X[self.feature].clip(upper=self.cap).to_numpy()
        self.table_ = pd.Series(np.asarray(y)).groupby(k).mean()
        self.prior_ = float(np.mean(y))
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.table_ is None:
            raise ValueError("FrequencyRateBaseline is not fitted.")
        k = X[self.feature].clip(upper=self.cap)
        prob_1 = k.map(self.table_).fillna(self.prior_).to_numpy(dtype=float)
        return np.column_stack([1.0 - prob_1, prob_1])

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)


class LogisticRegressionBaseline:
    """
    Linear Benchmark:
    - numeric features: median imputation + standard scaling
    - categorical features (pandas `category` / object dtype, e.g. demographics):
      one-hot encoding (unknown levels ignored at predict time)
    followed by L2-regularized Logistic Regression.
    """
    def __init__(self, C: Optional[float] = None, random_state: int = 42):
        from src.config.settings import model_config
        self.C = model_config.logistic_C if C is None else C
        self.random_state = random_state
        self.pipeline: Optional[Pipeline] = None
        self.feature_names_: List[str] = []
        self.categorical_features_: List[str] = []
        self.numeric_features_: List[str] = []

    def _prepare(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X[self.feature_names_].copy()
        for c in self.categorical_features_:
            X[c] = X[c].astype(str)
        return X

    def fit(self, X: pd.DataFrame, y: pd.Series):
        self.feature_names_ = list(X.columns)
        self.categorical_features_ = [
            c for c in X.columns if X[c].dtype.name in ("category", "object")
        ]
        self.numeric_features_ = [c for c in X.columns if c not in self.categorical_features_]

        transformers = [
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ]), self.numeric_features_),
        ]
        if self.categorical_features_:
            transformers.append(
                ("cat", OneHotEncoder(handle_unknown="ignore"), self.categorical_features_)
            )
        self.pipeline = Pipeline([
            ("preprocess", ColumnTransformer(transformers)),
            ("classifier", LogisticRegression(
                C=self.C,
                max_iter=2000,
                random_state=self.random_state,
                solver="lbfgs",
            )),
        ])
        self.pipeline.fit(self._prepare(X), y)
        logger.info(
            f"Fitted Logistic Regression baseline on {len(X):,} samples: "
            f"{len(self.numeric_features_)} numeric + {len(self.categorical_features_)} one-hot categorical features."
        )
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        if self.pipeline is None:
            raise ValueError("LogisticRegressionBaseline is not fitted.")
        return self.pipeline.predict_proba(self._prepare(X))

    def predict(self, X: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= threshold).astype(int)
