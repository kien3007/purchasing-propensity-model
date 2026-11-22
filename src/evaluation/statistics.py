"""
Statistical uncertainty for model evaluation.

- bootstrap_ci: percentile bootstrap confidence interval of a metric.
- paired_bootstrap_test: paired bootstrap comparison of two models scored on
  the SAME observations (each resample evaluates both models on identical rows,
  so shared sampling noise cancels out and the test is far more sensitive than
  comparing two independent intervals).

Resampling is done at the row level (household x cutoff). Rows from the same
household at different cutoffs are correlated, so these intervals are slightly
optimistic; the rolling backtest (src/pipelines/backtest.py) complements them
with across-time variation.
"""
from typing import Callable, Dict

import numpy as np
from sklearn.metrics import brier_score_loss, roc_auc_score

MetricFn = Callable[[np.ndarray, np.ndarray], float]


def brier_skill_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """1 - Brier / Brier(constant base-rate forecast). 0 = no skill, 1 = perfect."""
    y_true = np.asarray(y_true)
    ref = brier_score_loss(y_true, np.full(len(y_true), y_true.mean()))
    return float(1.0 - brier_score_loss(y_true, y_prob) / ref) if ref > 0 else 0.0


METRICS: Dict[str, MetricFn] = {
    "roc_auc": lambda y, p: float(roc_auc_score(y, p)),
    "brier_skill_score": brier_skill_score,
}


def _resample_indices(n: int, n_boot: int, seed: int):
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield rng.integers(0, n, n)


def bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    metric_fn: MetricFn,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Point estimate and (1 - alpha) percentile bootstrap interval of a metric."""
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    stats = []
    for idx in _resample_indices(len(y_true), n_boot, seed):
        yt = y_true[idx]
        if yt.min() == yt.max():  # degenerate resample (single class)
            continue
        stats.append(metric_fn(yt, y_prob[idx]))
    return {
        "estimate": metric_fn(y_true, y_prob),
        "ci_low": float(np.percentile(stats, 100 * alpha / 2)),
        "ci_high": float(np.percentile(stats, 100 * (1 - alpha / 2))),
    }


def paired_bootstrap_test(
    y_true: np.ndarray,
    y_prob_a: np.ndarray,
    y_prob_b: np.ndarray,
    metric_fn: MetricFn,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Difference metric(A) - metric(B) with a paired bootstrap interval and a
    two-sided bootstrap p-value for H0: no difference.
    """
    y_true = np.asarray(y_true)
    a, b = np.asarray(y_prob_a), np.asarray(y_prob_b)
    diffs = []
    for idx in _resample_indices(len(y_true), n_boot, seed):
        yt = y_true[idx]
        if yt.min() == yt.max():
            continue
        diffs.append(metric_fn(yt, a[idx]) - metric_fn(yt, b[idx]))
    diffs = np.asarray(diffs)
    share_le_0 = float(np.mean(diffs <= 0))
    share_ge_0 = float(np.mean(diffs >= 0))
    return {
        "diff": metric_fn(y_true, a) - metric_fn(y_true, b),
        "ci_low": float(np.percentile(diffs, 100 * alpha / 2)),
        "ci_high": float(np.percentile(diffs, 100 * (1 - alpha / 2))),
        "p_value": float(min(1.0, 2 * min(share_le_0, share_ge_0))),
    }
