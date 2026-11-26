"""
7-fold rolling-backtest confirmation of the temporal research features
(personal survival probability + historical 14-day hit rate) for LightGBM and Logistic Regression.

Usage:  python -m src.experiments.feature_backtest
Output: docs/reports/experiments/feature_backtest.{csv,md}
"""
import logging

import pandas as pd
from sklearn.metrics import roc_auc_score

from src.evaluation.statistics import METRICS, paired_bootstrap_test
from src.experiments.common import Dataset, categorical, core_columns, fold_cutoffs, md_table, save, setup_logging
from src.features.feature_builder import FEATURE_GROUPS
from src.models.baselines import LogisticRegressionBaseline
from src.models.trainer import LightGBMPropensityModel
from src.pipelines.backtest import TEST_CUTOFFS

logger = logging.getLogger("experiments.feature_backtest")
CONFIGS = {"core": [], "+survival": ["personal_survival"], "+survival+hit_rate": ["personal_survival", "hit_rate_history"]}


def main():
    setup_logging()
    ds = Dataset(extended=True)
    rows = []
    for T in TEST_CUTOFFS:
        train, val = fold_cutoffs(T)
        Xtr, ytr = ds.build(train)
        Xva, yva = ds.build(val)
        Xte, yte = ds.build([T])
        core = core_columns(Xtr)
        cats = categorical(Xtr, core)
        y = yte.to_numpy()
        probs = {}
        for name, groups in CONFIGS.items():
            cols = core + [c for g in groups for c in FEATURE_GROUPS[g]]
            probs[("LightGBM", name)] = LightGBMPropensityModel().fit(Xtr[cols], ytr, Xva[cols], yva, categorical_features=cats).predict_proba(Xte[cols])[:, 1]
            probs[("Logistic", name)] = LogisticRegressionBaseline().fit(Xtr[cols], ytr).predict_proba(Xte[cols])[:, 1]
        for (model, name), p in probs.items():
            r = {"test_cutoff": T, "model": model, "config": name, "roc_auc": roc_auc_score(y, p)}
            if name != "core":
                t = paired_bootstrap_test(y, p, probs[(model, "core")], METRICS["roc_auc"], n_boot=500)
                r.update({"delta_vs_core": t["diff"], "ci_low": t["ci_low"], "ci_high": t["ci_high"]})
            rows.append(r)
        logger.info(f"fold {T} done")
    res = pd.DataFrame(rows)
    summ = res[res["config"] != "core"].groupby(["model", "config"]).agg(
        mean_delta=("delta_vs_core", "mean"), folds_better=("delta_vs_core", lambda x: int((x > 0).sum())),
        folds_ci_excl_0=("ci_low", lambda x: int((x > 0).sum()))).reset_index()
    note = "Mean ROC-AUC:\n\n" + md_table(res.groupby(["model", "config"])["roc_auc"].mean().to_frame(), index=True) + \
           "\n\nDelta vs core (paired bootstrap per fold):\n\n" + md_table(summ)
    save(res, "feature_backtest", "Temporal research features: 7-fold confirmation", note)


if __name__ == "__main__":
    main()
