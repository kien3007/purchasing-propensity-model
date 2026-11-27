"""
LightGBM hyperparameter check.

Runs on the production feature set (SELECTED_FEATURES).
1. Random search over 30 configurations, each scored on the validation cutoffs (test never used).
2. 7-fold rolling backtest: the production (shallow) configuration vs the previous defaults.

Usage:  python -m src.experiments.hyperparameter_search
Output: docs/reports/experiments/hyperparameter_search.{csv,md}, shallow_vs_previous_backtest.{csv,md}
"""
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config.settings import time_config
from src.evaluation.statistics import METRICS, brier_skill_score, paired_bootstrap_test
from src.experiments.common import PREVIOUS_LGB_PARAMS, Dataset, categorical, fold_cutoffs, save, setup_logging
from src.features.production import SELECTED_FEATURES
from src.models.trainer import LightGBMPropensityModel
from src.pipelines.backtest import TEST_CUTOFFS

logger = logging.getLogger("experiments.hyperparameter_search")
N_CONFIGS = 30


def random_search(ds: Dataset) -> pd.DataFrame:
    cols = list(SELECTED_FEATURES)
    Xtr, ytr = ds.build(time_config.train_cutoffs)
    Xva, yva = ds.build(time_config.val_cutoffs)
    Xtr, Xva = Xtr[cols], Xva[cols]
    cats = categorical(Xtr, cols)
    rng = np.random.default_rng(0)
    rows = []
    for i in range(N_CONFIGS + 1):
        if i == 0:
            p, name = dict(PREVIOUS_LGB_PARAMS), "previous defaults"
        else:
            p = {
                "learning_rate": float(10 ** rng.uniform(-2.3, -1.0)),
                "num_leaves": int(rng.choice([7, 15, 31, 63, 127])),
                "max_depth": int(rng.choice([-1, 3, 4, 6, 8])),
                "min_child_samples": int(rng.choice([10, 20, 50, 100, 200, 400])),
                "subsample": float(rng.uniform(0.6, 1.0)),
                "colsample_bytree": float(rng.uniform(0.4, 1.0)),
            }
            name = f"random #{i}"
        m = LightGBMPropensityModel(**p).fit(Xtr, ytr, Xva, yva, categorical_features=cats)
        rows.append({"config": name, **p, "val_roc_auc": roc_auc_score(yva, m.predict_proba(Xva)[:, 1])})
    return pd.DataFrame(rows).sort_values("val_roc_auc", ascending=False)


def shallow_vs_previous(ds: Dataset) -> pd.DataFrame:
    rows = []
    for T in TEST_CUTOFFS:
        train, val = fold_cutoffs(T)
        Xtr, ytr = ds.build(train)
        Xva, yva = ds.build(val)
        Xte, yte = ds.build([T])
        cols = list(SELECTED_FEATURES)
        Xtr, Xva, Xte = Xtr[cols], Xva[cols], Xte[cols]
        cats = categorical(Xtr, cols)
        p_prev = LightGBMPropensityModel(**PREVIOUS_LGB_PARAMS).fit(Xtr, ytr, Xva, yva, categorical_features=cats).predict_proba(Xte)[:, 1]
        p_new = LightGBMPropensityModel().fit(Xtr, ytr, Xva, yva, categorical_features=cats).predict_proba(Xte)[:, 1]
        y = yte.to_numpy()
        t = paired_bootstrap_test(y, p_new, p_prev, METRICS["roc_auc"], n_boot=500)
        rows.append({"test_cutoff": T, "auc_previous": roc_auc_score(y, p_prev), "auc_shallow": roc_auc_score(y, p_new),
                     "bss_previous": brier_skill_score(y, p_prev), "bss_shallow": brier_skill_score(y, p_new),
                     "delta_auc": t["diff"], "ci_low": t["ci_low"], "ci_high": t["ci_high"]})
    return pd.DataFrame(rows)


def main():
    setup_logging()
    ds = Dataset(extended=True)
    rs = random_search(ds)
    prev = rs.loc[rs["config"] == "previous defaults", "val_roc_auc"].iloc[0]
    save(rs, "hyperparameter_search", "LightGBM random search (validation cutoffs)",
         f"Validation ROC-AUC range over {N_CONFIGS} random configs: {rs['val_roc_auc'].min():.4f}–{rs['val_roc_auc'].max():.4f}; "
         f"previous defaults: {prev:.4f}.")
    bt = shallow_vs_previous(ds)
    save(bt, "shallow_vs_previous_backtest", "Shallow-tree configuration vs previous defaults (7-fold backtest)",
         f"Mean ROC-AUC {bt['auc_previous'].mean():.4f} -> {bt['auc_shallow'].mean():.4f} "
         f"(better in {(bt['delta_auc'] > 0).sum()}/7); mean BSS {bt['bss_previous'].mean():.4f} -> {bt['bss_shallow'].mean():.4f} "
         f"(better in {(bt['bss_shallow'] > bt['bss_previous']).sum()}/7).")


if __name__ == "__main__":
    main()
