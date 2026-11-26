"""
Prediction-window sensitivity: 7-day vs 14-day horizon, same pipeline, cutoffs and production features.

Usage:  python -m src.experiments.horizon_sensitivity
Output: docs/reports/experiments/horizon_sensitivity.{csv,md}, horizon_backtest.{csv,md}
"""
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config.settings import time_config
from src.evaluation.metrics import compute_decile_lift
from src.evaluation.statistics import METRICS, bootstrap_ci, brier_skill_score
from src.experiments.common import Dataset, categorical, fold_cutoffs, md_table, save, setup_logging
from src.features.production import SELECTED_FEATURES
from src.models.baselines import FrequencyRateBaseline, HeuristicRecencyBaseline, LogisticRegressionBaseline
from src.models.trainer import LightGBMPropensityModel
from src.pipelines.backtest import TEST_CUTOFFS

logger = logging.getLogger("experiments.horizon_sensitivity")
HORIZONS = [14, 7]


def fit_all(Xtr, ytr, Xva, yva, cols):
    cats = categorical(Xtr, cols)
    return {
        "Heuristic": HeuristicRecencyBaseline().fit(Xtr[cols], ytr),
        "FrequencyRule": FrequencyRateBaseline().fit(Xtr[cols], ytr),
        "Logistic": LogisticRegressionBaseline().fit(Xtr[cols], ytr),
        "LightGBM": LightGBMPropensityModel().fit(Xtr[cols], ytr, Xva[cols], yva, categorical_features=cats),
    }


def main():
    setup_logging()
    ds = Dataset(extended=True)
    rows = []
    for H in HORIZONS:
        Xtr, ytr = ds.build(time_config.train_cutoffs, H)
        Xva, yva = ds.build(time_config.val_cutoffs, H)
        Xte, yte = ds.build(time_config.test_cutoffs, H)
        cols = list(SELECTED_FEATURES)
        y = yte.to_numpy()
        for name, m in fit_all(Xtr, ytr, Xva, yva, cols).items():
            p = m.predict_proba(Xte[cols])[:, 1]
            dec = compute_decile_lift(y, p)
            ci = bootstrap_ci(y, p, METRICS["roc_auc"], n_boot=300)
            rows.append({"horizon": H, "model": name, "base_rate": y.mean(), "roc_auc": ci["estimate"],
                         "roc_ci_low": ci["ci_low"], "roc_ci_high": ci["ci_high"], "bss": brier_skill_score(y, p),
                         "top10_lift": dec.loc[0, "lift"], "max_lift": 1 / y.mean(),
                         "gains_top30": dec.loc[2, "cum_gains_pct"]})
    save(pd.DataFrame(rows), "horizon_sensitivity", "7-day vs 14-day horizon: OOT test set (cutoffs 650/680)")

    bt = []
    for H in HORIZONS:
        for T in TEST_CUTOFFS:
            train, val = fold_cutoffs(T, H)
            Xtr, ytr = ds.build(train, H)
            Xva, yva = ds.build(val, H)
            Xte, yte = ds.build([T], H)
            cols = list(SELECTED_FEATURES)
            y = yte.to_numpy()
            for name, m in fit_all(Xtr, ytr, Xva, yva, cols).items():
                p = m.predict_proba(Xte[cols])[:, 1]
                bt.append({"horizon": H, "test_cutoff": T, "model": name, "roc_auc": roc_auc_score(y, p),
                           "bss": brier_skill_score(y, p), "base_rate": y.mean()})
        logger.info(f"horizon {H} backtest done")
    bt = pd.DataFrame(bt)
    summ = bt.groupby(["horizon", "model"])[["roc_auc", "bss", "base_rate"]].mean()
    save(bt, "horizon_backtest", "7-day vs 14-day horizon: 7-fold rolling backtest", md_table(summ, index=True))


if __name__ == "__main__":
    main()
