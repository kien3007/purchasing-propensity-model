"""
Model development on the train / validation cutoffs only (the OOT test cutoffs are never touched).

1. Baselines: the four rules are fitted on the train cutoffs and scored on the validation cutoffs.
   They set the bar every learned model has to clear.
2. Draft models: Logistic Regression (C = 1) and LightGBM (library defaults) on the full pool (254)
   and on the statistically filtered set (186): does dropping the near-duplicates cost anything?
3. Tuning on the filtered set:
   - Logistic Regression: grid over the regularisation strength C;
   - LightGBM: the previous shallow configuration, the library defaults and N_CONFIGS random configurations.
   Each is scored by validation ROC-AUC (LightGBM early-stops on the validation cutoffs).
4. Model choice, fixed before the test set is opened: the higher validation ROC-AUC wins; if the two
   models are within CHOICE_TOLERANCE, the higher validation Brier Skill Score wins. The rolling backtest
   is not used here because its last folds (620, 648, 676) lie inside the test period.

Usage:  python -m src.experiments.model_development
Output: docs/reports/experiments/{baselines_validation, draft_models_validation, logistic_tuning,
        hyperparameter_search}.{csv,md} and model_choice.json
"""
import json
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config.settings import time_config
from src.evaluation.statistics import brier_skill_score
from src.experiments.common import EXP_DIR, Dataset, categorical, save, setup_logging
from src.features.feature_builder import ALL_GROUPS
from src.features.production import SELECTED_FEATURES
from src.models.baselines import (BaseRateBaseline, FrequencyRateBaseline, HeuristicRecencyBaseline,
                                  LogisticRegressionBaseline, PersistenceBaseline)
from src.models.trainer import LightGBMPropensityModel

logger = logging.getLogger("experiments.model_development")
N_CONFIGS = 30
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0]
CHOICE_TOLERANCE = 0.001
LIBRARY_DEFAULTS = dict(learning_rate=0.1, max_depth=-1, num_leaves=31, min_child_samples=20,
                        subsample=1.0, subsample_freq=0, colsample_bytree=1.0)
# production configuration before this search (shallow trees)
PREVIOUS_SHALLOW = dict(learning_rate=0.03, max_depth=3, num_leaves=8, min_child_samples=400,
                        subsample=0.7, subsample_freq=1, colsample_bytree=0.95)


def _scores(y, p) -> dict:
    y = np.asarray(y)
    return {"val_roc_auc": roc_auc_score(y, p), "val_bss": brier_skill_score(y, p)}


def _lgb(params, Xtr, ytr, Xva, yva, cols):
    m = LightGBMPropensityModel(**params).fit(Xtr[cols], ytr, Xva[cols], yva,
                                              categorical_features=categorical(Xtr, cols))
    return m, m.predict_proba(Xva[cols])[:, 1]


def _lr(C, Xtr, ytr, Xva, cols):
    return LogisticRegressionBaseline(C=C).fit(Xtr[cols], ytr).predict_proba(Xva[cols])[:, 1]


def baselines(Xtr, ytr, Xva, yva) -> pd.DataFrame:
    rules = [("Base_Rate", BaseRateBaseline()), ("Persistence_7d", PersistenceBaseline()),
             ("Heuristic_Rule", HeuristicRecencyBaseline()), ("Frequency_Rate_60d", FrequencyRateBaseline())]
    return pd.DataFrame([{"model": n, **_scores(yva, r.fit(Xtr, ytr).predict_proba(Xva)[:, 1])} for n, r in rules])


def draft_models(Xtr, ytr, Xva, yva, pool, kept) -> pd.DataFrame:
    rows = []
    for set_name, cols in [(f"pool ({len(pool)})", pool), (f"filtered ({len(kept)})", kept)]:
        rows.append({"model": "Logistic_Regression (C=1)", "features": set_name,
                     **_scores(yva, _lr(1.0, Xtr, ytr, Xva, cols))})
        _, p = _lgb(LIBRARY_DEFAULTS, Xtr, ytr, Xva, yva, cols)
        rows.append({"model": "LightGBM (library defaults)", "features": set_name, **_scores(yva, p)})
        logger.info(f"Draft models on {set_name} done")
    return pd.DataFrame(rows)


def tune_logistic(Xtr, ytr, Xva, yva, cols) -> pd.DataFrame:
    rows = []
    for C in C_GRID:
        rows.append({"C": C, **_scores(yva, _lr(C, Xtr, ytr, Xva, cols))})
        logger.info(f"LR C={C}: {rows[-1]['val_roc_auc']:.4f}")
    return pd.DataFrame(rows).sort_values("val_roc_auc", ascending=False)


def _random_config(rng) -> dict:
    return {"learning_rate": float(10 ** rng.uniform(-2.3, -1.0)),
            "num_leaves": int(rng.choice([7, 15, 31, 63, 127])),
            "max_depth": int(rng.choice([-1, 3, 4, 6, 8])),
            "min_child_samples": int(rng.choice([10, 20, 50, 100, 200, 400])),
            "subsample": float(rng.uniform(0.6, 1.0)), "subsample_freq": 1,
            "colsample_bytree": float(rng.uniform(0.4, 1.0))}


def tune_lightgbm(Xtr, ytr, Xva, yva, cols) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    configs = [("previous shallow", PREVIOUS_SHALLOW), ("library defaults", LIBRARY_DEFAULTS)]
    configs += [(f"random #{i}", _random_config(rng)) for i in range(1, N_CONFIGS + 1)]
    rows = []
    for name, p in configs:
        m, prob = _lgb(p, Xtr, ytr, Xva, yva, cols)
        rows.append({"config": name, **p, "n_trees": int(m.model.best_iteration_ or m.params["n_estimators"]),
                     **_scores(yva, prob)})
        logger.info(f"LGB {name}: {rows[-1]['val_roc_auc']:.4f}")
    return pd.DataFrame(rows).sort_values("val_roc_auc", ascending=False)


def choose(lr_best: pd.Series, lgb_best: pd.Series) -> dict:
    gap = lgb_best["val_roc_auc"] - lr_best["val_roc_auc"]
    if abs(gap) >= CHOICE_TOLERANCE:
        winner, rule = ("LightGBM" if gap > 0 else "Logistic_Regression"), "validation ROC-AUC"
    else:
        winner = "LightGBM" if lgb_best["val_bss"] >= lr_best["val_bss"] else "Logistic_Regression"
        rule = f"validation ROC-AUC within {CHOICE_TOLERANCE} -> validation Brier Skill Score"
    return {"winner": winner, "rule": rule, "roc_auc_gap_lgb_minus_lr": float(gap),
            "logistic": {"C": float(lr_best["C"]), "val_roc_auc": float(lr_best["val_roc_auc"]),
                         "val_bss": float(lr_best["val_bss"])},
            "lightgbm": {k: (v.item() if hasattr(v, "item") else v) for k, v in lgb_best.items()}}


def main():
    setup_logging()
    ds = Dataset(extended=True)
    Xtr, ytr = ds.build(time_config.train_cutoffs)
    Xva, yva = ds.build(time_config.val_cutoffs)
    pool = [f for g in ALL_GROUPS.values() for f in g]
    kept = list(SELECTED_FEATURES)

    base = baselines(Xtr, ytr, Xva, yva)
    save(base, "baselines_validation", "Baselines fitted on train, scored on validation",
         "Train cutoffs 200..494, validation cutoffs 501..592. The test cutoffs are not used.")

    draft = draft_models(Xtr, ytr, Xva, yva, pool, kept)
    save(draft, "draft_models_validation", "Draft models: full pool vs filtered set (validation)",
         "Logistic Regression C = 1; LightGBM library defaults with early stopping on validation.")

    lr = tune_logistic(Xtr, ytr, Xva, yva, kept)
    save(lr, "logistic_tuning", f"Logistic Regression: C grid on the {len(kept)} filtered features (validation)")

    lgb = tune_lightgbm(Xtr, ytr, Xva, yva, kept)
    save(lgb, "hyperparameter_search", f"LightGBM: {N_CONFIGS} random configs + previous shallow + library defaults "
         f"on the {len(kept)} filtered features (validation)",
         f"Validation ROC-AUC range: {lgb['val_roc_auc'].min():.4f}–{lgb['val_roc_auc'].max():.4f}.")

    choice = choose(lr.iloc[0], lgb.iloc[0])
    (EXP_DIR / "model_choice.json").write_text(json.dumps(choice, indent=2), encoding="utf-8")
    logger.info(f"Model choice: {choice}")
    return choice


if __name__ == "__main__":
    main()
