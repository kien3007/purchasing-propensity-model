"""
Two design questions about the sampling windows (mentor feedback):

1. Lookback length: features from the last 90 / 180 / 365 days, or the full history up to t0?
2. Cutoff spacing: train cutoffs every 30 or 14 days vs every 7 days (= label window: no overlap, no gap).

Runs on the production feature set (SELECTED_FEATURES). Decisions use the validation cutoffs (501..592);
the 7-fold rolling backtest confirms.
LightGBM ROC-AUC is the mean over 3 seeds on validation; Logistic Regression is deterministic.

Usage:  python -m src.experiments.window_design
Output: docs/reports/experiments/lookback_length.{csv,md}, cutoff_spacing.{csv,md}
"""
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config.settings import time_config
from src.evaluation.statistics import brier_skill_score
from src.experiments.common import Dataset, categorical, fold_cutoffs, md_table, save, setup_logging
from src.features.production import SELECTED_FEATURES
from src.models.baselines import LogisticRegressionBaseline
from src.models.trainer import LightGBMPropensityModel
from src.pipelines.backtest import TEST_CUTOFFS

logger = logging.getLogger("experiments.window_design")
SEEDS = [0, 1, 2]
LOOKBACKS = {"90 ngày": 90, "180 ngày (cách cũ)": 180, "365 ngày": 365, "toàn bộ lịch sử (đang dùng)": 711}
SPACINGS = {"30 ngày": 30, "14 ngày": 14, "7 ngày (= cửa sổ nhãn, đang dùng)": 7}
HORIZON = time_config.prediction_window_days


def evaluate(train, val, test, ds):
    """LightGBM (3 seeds) + Logistic on the given cutoffs; returns validation/test ROC-AUC and BSS."""
    Xtr, ytr = ds.build(train)
    Xva, yva = ds.build(val)
    Xte, yte = ds.build(test)
    cols = list(SELECTED_FEATURES)
    cats = categorical(Xtr, cols)
    lv, lt, lb = [], [], []
    for s in SEEDS:
        m = LightGBMPropensityModel(random_state=s).fit(Xtr[cols], ytr, Xva[cols], yva, categorical_features=cats)
        pv, pt = m.predict_proba(Xva[cols])[:, 1], m.predict_proba(Xte[cols])[:, 1]
        lv.append(roc_auc_score(yva, pv))
        lt.append(roc_auc_score(yte, pt))
        lb.append(brier_skill_score(yte.to_numpy(), pt))
    lr = LogisticRegressionBaseline().fit(Xtr[cols], ytr)
    return {"train_rows": len(Xtr), "lgb_val_auc": np.mean(lv), "lgb_auc": np.mean(lt), "lgb_bss": np.mean(lb),
            "lr_val_auc": roc_auc_score(yva, lr.predict_proba(Xva[cols])[:, 1]),
            "lr_auc": roc_auc_score(yte, lr.predict_proba(Xte[cols])[:, 1])}


def backtest(ds, spacing=time_config.cutoff_spacing_days):
    """7-fold rolling backtest (val T-14, test T, train from day 200 every `spacing` days); mean over folds."""
    rows = []
    for T in TEST_CUTOFFS:
        train, val = fold_cutoffs(T, HORIZON, spacing)
        r = evaluate(train, val, [T], ds)
        rows.append(r)
    out = pd.DataFrame(rows)
    return {"bt_lgb_auc": out["lgb_auc"].mean(), "bt_lgb_bss": out["lgb_bss"].mean(), "bt_lr_auc": out["lr_auc"].mean()}


def main():
    setup_logging()
    val = time_config.val_cutoffs

    # 1. Lookback length (cutoffs unchanged)
    rows = []
    for name, L in LOOKBACKS.items():
        ds = Dataset(extended=True, lookback_days=L)
        r = {"lookback": name, **evaluate(time_config.train_cutoffs, val, val, ds), **backtest(ds)}
        r.pop("lgb_auc"); r.pop("lgb_bss"); r.pop("lr_auc")  # test == val here; backtest gives the test view
        rows.append(r)
        logger.info(f"lookback {name}: val {r['lgb_val_auc']:.4f}, backtest {r['bt_lgb_auc']:.4f}")
    lb = pd.DataFrame(rows)
    save(lb, "lookback_length", "Lookback length of the feature window (cutoffs unchanged)",
         f"Validation = cutoffs {val[0]}..{val[-1]} (LightGBM mean of 3 seeds). Backtest = mean of the 7 rolling folds.")

    # 2. Cutoff spacing (lookback 180, same validation/test cutoffs, same 200..500 train range)
    ds = Dataset(extended=True)
    rows = []
    for name, step in SPACINGS.items():
        train = list(range(200, min(val) - HORIZON + 1, step))
        assert max(train) + HORIZON <= min(val)
        r = {"spacing": name, "n_train_cutoffs": len(train),
             **evaluate(train, val, time_config.test_cutoffs, ds), **backtest(ds, step)}
        rows.append(r)
        logger.info(f"spacing {name}: {len(train)} cutoffs, val {r['lgb_val_auc']:.4f}, backtest {r['bt_lgb_auc']:.4f}")
    sp = pd.DataFrame(rows)
    save(sp, "cutoff_spacing", f"Spacing between training cutoffs (full history, horizon {HORIZON})",
         f"Validation = cutoffs {val[0]}..{val[-1]}; test = {time_config.test_cutoffs[0]}..{time_config.test_cutoffs[-1]} "
         "(shown for transparency); backtest = mean of 7 folds "
         "(train cutoffs every `spacing` days).")


if __name__ == "__main__":
    main()
