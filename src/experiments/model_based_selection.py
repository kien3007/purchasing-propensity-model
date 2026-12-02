"""
Model-based feature selection on top of the statistical filter (186 features), without tuning on the validation set.

Rules fixed BEFORE running (so the validation set decides one number only):
1. Ranking: Tree Gain of LightGBM, mean over RANK_SEEDS seeds, fitted on the TRAIN cutoffs only
   (fixed number of trees, no early stopping, so the validation cutoffs play no part in the ranking).
2. Choosing k: validation ROC-AUC (mean over EVAL_SEEDS seeds, early stopping on validation as in the main model)
   of the top-k features for k in K_GRID. Keep the SMALLEST k whose score is within TOLERANCE of the best k.
3. Check: Logistic Regression on the same sets, and the rolling backtest on folds that end before the test
   period (508..592). The test cutoffs are never used.

Usage:  python -m src.experiments.model_based_selection
Output: docs/reports/experiments/model_based_selection.{csv,md}, model_based_selection_ranking.csv,
        model_based_selection_backtest.csv
"""
import json
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config.settings import time_config
from src.evaluation.statistics import brier_skill_score, paired_bootstrap_test, METRICS
from src.experiments.common import EXP_DIR, Dataset, categorical, fold_cutoffs, md_table, setup_logging
from src.features.production import SELECTED_FEATURES
from src.models.baselines import LogisticRegressionBaseline
from src.models.trainer import LightGBMPropensityModel

logger = logging.getLogger("experiments.model_based_selection")
RANK_SEEDS = [0, 1, 2, 3, 4]
EVAL_SEEDS = [0, 1, 2]
K_GRID = [186, 150, 120, 100, 75, 50, 40, 30, 20]
TOLERANCE = 0.0002          # about twice the seed noise of validation ROC-AUC
RANK_TREES = 575            # trees of the main model; fixed so no validation set is needed for ranking
BACKTEST_FOLDS = [508, 536, 564, 592]   # folds whose test cutoff lies before the test period


def rank_by_gain(Xtr, ytr, cols) -> pd.Series:
    """Mean Tree Gain over RANK_SEEDS seeds, train cutoffs only."""
    gains = []
    for seed in RANK_SEEDS:
        m = LightGBMPropensityModel(n_estimators=RANK_TREES, random_state=seed).fit(
            Xtr[cols], ytr, categorical_features=categorical(Xtr, cols))
        gains.append(pd.Series(m.model.booster_.feature_importance("gain"), index=cols))
        logger.info(f"ranking seed {seed} done")
    gain = pd.concat(gains, axis=1)
    out = pd.DataFrame({"gain_mean": gain.mean(axis=1), "gain_cv": gain.std(axis=1) / gain.mean(axis=1)})
    return out.sort_values("gain_mean", ascending=False)


def val_auc(cols, Xtr, ytr, Xva, yva):
    scores = []
    for seed in EVAL_SEEDS:
        m = LightGBMPropensityModel(random_state=seed).fit(Xtr[cols], ytr, Xva[cols], yva,
                                                           categorical_features=categorical(Xtr, cols))
        scores.append(roc_auc_score(yva, m.predict_proba(Xva[cols])[:, 1]))
    return float(np.mean(scores)), float(np.std(scores))


def main():
    setup_logging()
    ds = Dataset(extended=True)
    all_cols = list(SELECTED_FEATURES)
    Xtr, ytr = ds.build(time_config.train_cutoffs)
    Xva, yva = ds.build(time_config.val_cutoffs)

    ranking = rank_by_gain(Xtr, ytr, all_cols)
    ranking.to_csv(EXP_DIR / "model_based_selection_ranking.csv")
    order = list(ranking.index)
    logger.info("top 10: " + ", ".join(order[:10]))

    rows = []
    for k in K_GRID:
        cols = [c for c in all_cols if c in set(order[:k])]            # keep the production column order
        lgb_mean, lgb_std = val_auc(cols, Xtr, ytr, Xva, yva)
        lr = roc_auc_score(yva, LogisticRegressionBaseline().fit(Xtr[cols], ytr).predict_proba(Xva[cols])[:, 1])
        rows.append({"k": k, "val_lgb_auc": lgb_mean, "val_lgb_std": lgb_std, "val_lr_auc": lr})
        logger.info(f"k={k}: LightGBM {lgb_mean:.4f} (±{lgb_std:.4f}), Logistic {lr:.4f}")
    curve = pd.DataFrame(rows)
    best = curve["val_lgb_auc"].max()
    chosen_k = int(curve.loc[curve["val_lgb_auc"] >= best - TOLERANCE, "k"].min())
    curve["chosen"] = curve["k"] == chosen_k
    chosen_cols = [c for c in all_cols if c in set(order[:chosen_k])]
    logger.info(f"best {best:.4f}; chosen k = {chosen_k} (smallest within {TOLERANCE} of the best)")

    # rolling backtest on folds before the test period: chosen set vs all 186 features
    bt = []
    for T in BACKTEST_FOLDS:
        train, val = fold_cutoffs(T)
        Xa, ya = ds.build(train)
        Xb, yb = ds.build(val)
        Xc, yc = ds.build([T])
        y = yc.to_numpy()
        res = {}
        for name, cols in (("all_186", all_cols), (f"top_{chosen_k}", chosen_cols)):
            m = LightGBMPropensityModel().fit(Xa[cols], ya, Xb[cols], yb, categorical_features=categorical(Xa, cols))
            res[name] = m.predict_proba(Xc[cols])[:, 1]
        t = paired_bootstrap_test(y, res[f"top_{chosen_k}"], res["all_186"], METRICS["roc_auc"], n_boot=500)
        bt.append({"test_cutoff": T, "auc_all": roc_auc_score(y, res["all_186"]),
                   "auc_chosen": roc_auc_score(y, res[f"top_{chosen_k}"]),
                   "bss_all": brier_skill_score(y, res["all_186"]), "bss_chosen": brier_skill_score(y, res[f"top_{chosen_k}"]),
                   "delta_auc": t["diff"], "ci_low": t["ci_low"], "ci_high": t["ci_high"]})
        logger.info(f"fold {T}: all {bt[-1]['auc_all']:.4f} vs top-{chosen_k} {bt[-1]['auc_chosen']:.4f}")
    bt = pd.DataFrame(bt)
    bt.to_csv(EXP_DIR / "model_based_selection_backtest.csv", index=False)

    curve.to_csv(EXP_DIR / "model_based_selection.csv", index=False)
    md = ["# Model-based feature selection on the 186 filtered features (no test data used)", "",
          f"Ranking: Tree Gain, mean of {len(RANK_SEEDS)} seeds, train cutoffs only. Validation chooses only k: the smallest k "
          f"within {TOLERANCE} of the best validation ROC-AUC ({best:.4f}). **Chosen k = {chosen_k}.**", "",
          md_table(curve), "",
          f"## Backtest, folds before the test period ({', '.join(map(str, BACKTEST_FOLDS))})", "", md_table(bt), "",
          f"Mean ROC-AUC: all 186 = {bt['auc_all'].mean():.4f}, top {chosen_k} = {bt['auc_chosen'].mean():.4f}; "
          f"mean Brier Skill Score: {bt['bss_all'].mean():.3f} vs {bt['bss_chosen'].mean():.3f}.", "",
          f"Top 15 by gain: {', '.join(order[:15])}"]
    (EXP_DIR / "model_based_selection.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (EXP_DIR / "model_based_selection_choice.json").write_text(
        json.dumps({"k": chosen_k, "features": chosen_cols}, indent=2, ensure_ascii=False), encoding="utf-8")
    return curve, bt


if __name__ == "__main__":
    main()
