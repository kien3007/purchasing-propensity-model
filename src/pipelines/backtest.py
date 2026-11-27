"""
Rolling-Origin (Expanding-Window) Backtest.

For each test cutoff T, a fresh set of models is trained using only the past:
    train cutoffs : 200, 207, ..., T - 14   (7-day grid; labels end by T - 7)
    val cutoff    : T - 7                   (labels end by T; LightGBM early stopping)
    test cutoff   : T                       (2,500 households)
so no fold ever sees label windows that overlap its test period.

Models (baseline ladder, simplest first): base rate, persistence ("shopped in the last 7 days"),
heuristic on-rhythm rule, naive frequency-rate lookup, Logistic Regression (numeric + one-hot), LightGBM.

Usage:
    python -m src.pipelines.backtest
Outputs:
    docs/reports/backtest_summary.md
    docs/reports/backtest_folds.csv
    docs/reports/backtest_comparisons.csv  (paired LightGBM vs alternatives, per fold)
"""
import logging
import sys
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config.settings import REPORTS_DIR, time_config
from src.data.loader import DataLoader
from src.evaluation.statistics import METRICS, paired_bootstrap_test
from src.features.production import SELECTED_FEATURES, make_extractor
from src.models.baselines import (BaseRateBaseline, FrequencyRateBaseline, HeuristicRecencyBaseline,
                                  LogisticRegressionBaseline, PersistenceBaseline)
from src.models.trainer import LightGBMPropensityModel
from src.pipelines.train_pipeline import build_dataset_for_cutoffs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("Backtest")

FIRST_TRAIN_CUTOFF = 200
STEP = time_config.cutoff_spacing_days  # cutoffs every 7 days (= label window), as in the main split
TEST_CUTOFFS = list(range(508, 676 + 1, 28))  # 508, 536, ..., 676: 7 folds on the 7-day grid
MODEL_ORDER = ["Base_Rate", "Persistence_7d", "Heuristic_Rule", "Frequency_Rate_60d", "Logistic_Regression", "LightGBM"]


def fold_cutoffs(test_cutoff: int) -> Dict[str, List[int]]:
    # Same grid as the main split: train ..., T-2*STEP | val T-STEP | test T
    train = list(range(FIRST_TRAIN_CUTOFF, test_cutoff - 2 * STEP + 1, STEP))
    val = [test_cutoff - STEP]
    # Guard: each set's label windows end no later than the next set's first cutoff
    delta = time_config.prediction_window_days
    assert max(train) + delta <= min(val) and max(val) + delta <= test_cutoff
    return {"train": train, "val": val, "test": [test_cutoff]}


class CutoffCache:
    """Builds each cutoff's feature/label matrix once and reuses it across folds."""

    def __init__(self, extractor, baskets):
        self.extractor, self.baskets, self.cache = extractor, baskets, {}

    def get(self, cutoffs: List[int]):
        for t0 in cutoffs:
            if t0 not in self.cache:
                X, y, cols = build_dataset_for_cutoffs(self.extractor, self.baskets, [t0])
                self.cache[t0] = (X, y)
        X = pd.concat([self.cache[t][0] for t in cutoffs], ignore_index=True)
        y = pd.concat([self.cache[t][1] for t in cutoffs], ignore_index=True)
        # demographics are categorical; restore dtype lost by concat of differing category sets
        for c in X.columns:
            if self.cache[cutoffs[0]][0][c].dtype.name == "category":
                X[c] = X[c].astype(str).astype("category")
        return X, y


def run_backtest() -> pd.DataFrame:
    logger.info("=== Starting Rolling-Origin Backtest ===")
    raw = DataLoader.load_all()
    baskets = DataLoader.build_trip_level_baskets(raw["transactions"], raw["products"])
    extractor = make_extractor(raw, baskets)  # full feature pool; LR / LightGBM use SELECTED_FEATURES
    cache = CutoffCache(extractor, baskets)
    feats = list(SELECTED_FEATURES)

    rows, comparisons = [], []
    for T in TEST_CUTOFFS:
        cuts = fold_cutoffs(T)
        Xtr, ytr = cache.get(cuts["train"])
        Xva, yva = cache.get(cuts["val"])
        Xte, yte = cache.get(cuts["test"])
        cats = [c for c in feats if Xtr[c].dtype.name == "category"]
        logger.info(f"Fold T={T}: train cutoffs {cuts['train'][0]}..{cuts['train'][-1]} ({len(Xtr):,} rows), val {cuts['val']}")

        lgb = LightGBMPropensityModel().fit(Xtr[feats], ytr, Xva[feats], yva, categorical_features=cats)
        probs = {
            "Base_Rate": BaseRateBaseline().fit(Xtr, ytr).predict_proba(Xte)[:, 1],
            "Persistence_7d": PersistenceBaseline().fit(Xtr, ytr).predict_proba(Xte)[:, 1],
            "Heuristic_Rule": HeuristicRecencyBaseline().fit(Xtr, ytr).predict_proba(Xte)[:, 1],
            "Frequency_Rate_60d": FrequencyRateBaseline().fit(Xtr, ytr).predict_proba(Xte)[:, 1],
            "Logistic_Regression": LogisticRegressionBaseline().fit(Xtr[feats], ytr).predict_proba(Xte[feats])[:, 1],
            "LightGBM": lgb.predict_proba(Xte[feats])[:, 1],
        }
        y = yte.to_numpy()
        for name, p in probs.items():
            rows.append({
                "test_cutoff": T, "model": name, "n_train": len(Xtr), "base_rate": float(y.mean()),
                **{m: fn(y, p) for m, fn in METRICS.items()},
            })
        for other in ["Logistic_Regression", "Frequency_Rate_60d", "Heuristic_Rule", "Persistence_7d"]:
            t = paired_bootstrap_test(y, probs["LightGBM"], probs[other], METRICS["roc_auc"], n_boot=500)
            comparisons.append({"test_cutoff": T, "vs": other, **t})

    folds = pd.DataFrame(rows)
    comps = pd.DataFrame(comparisons)
    folds.to_csv(REPORTS_DIR / "backtest_folds.csv", index=False)
    comps.to_csv(REPORTS_DIR / "backtest_comparisons.csv", index=False)
    write_markdown(folds, comps)
    logger.info(f"Saved backtest report to {REPORTS_DIR / 'backtest_summary.md'}")
    return folds


def write_markdown(folds: pd.DataFrame, comps: pd.DataFrame) -> None:
    auc = folds.pivot(index="test_cutoff", columns="model", values="roc_auc")[MODEL_ORDER]
    bss = folds.pivot(index="test_cutoff", columns="model", values="brier_skill_score")[MODEL_ORDER]
    base = folds.groupby("test_cutoff")["base_rate"].first()
    ntr = folds.groupby("test_cutoff")["n_train"].first()

    md = f"""# Rolling-Origin Backtest Report

Expanding-window backtest over {len(TEST_CUTOFFS)} test cutoffs. Each fold retrains every model using only
cutoffs on the {STEP}-day grid whose label windows end no later than the next set's first cutoff
(train: {FIRST_TRAIN_CUTOFF}, {FIRST_TRAIN_CUTOFF + STEP}, …, T−{2 * STEP}; early-stopping val: T−{STEP}; test: T). Models use the {len(SELECTED_FEATURES)} selected features.
Baselines, simplest first: `Base_Rate` (training purchase rate for everyone, no skill), `Persistence_7d`
(training purchase rate of households that did / did not shop in the last {time_config.prediction_window_days} days), `Heuristic_Rule`
(on-rhythm rule on urgency_ratio), `Frequency_Rate_60d` (training purchase rate for households with the same
`baskets_count_60d`), Logistic Regression on the selected features.

## ROC-AUC per fold

| Test cutoff | Train rows | Base rate | {' | '.join(MODEL_ORDER)} |
| :---: | :---: | :---: | {' | '.join([':---:'] * len(MODEL_ORDER))} |
"""
    for T in auc.index:
        md += f"| {T} | {ntr[T]:,} | {base[T]*100:.1f}% | " + " | ".join(f"{v:.4f}" for v in auc.loc[T]) + " |\n"
    md += "| **Mean ± std** | | | " + " | ".join(f"**{auc[c].mean():.4f} ± {auc[c].std():.4f}**" for c in MODEL_ORDER) + " |\n"

    md += f"""
## Brier Skill Score per fold

| Test cutoff | {' | '.join(MODEL_ORDER)} |
| :---: | {' | '.join([':---:'] * len(MODEL_ORDER))} |
"""
    for T in bss.index:
        md += f"| {T} | " + " | ".join(f"{v:.3f}" for v in bss.loc[T]) + " |\n"
    md += "| **Mean ± std** | " + " | ".join(f"**{bss[c].mean():.3f} ± {bss[c].std():.3f}**" for c in MODEL_ORDER) + " |\n"

    md += """
## LightGBM vs alternatives (ROC-AUC, paired bootstrap within each fold)

| Comparison | Folds where LightGBM is better | Mean difference | Folds with 95% CI excluding 0 |
| :--- | :---: | :---: | :---: |
"""
    for other, g in comps.groupby("vs"):
        wins = int((g["diff"] > 0).sum())
        sig = int(((g["ci_low"] > 0) | (g["ci_high"] < 0)).sum())
        md += f"| LightGBM − {other} | {wins} / {len(g)} | {g['diff'].mean():+.4f} | {sig} / {len(g)} |\n"

    md += "\n### Per-fold paired differences\n\n| Test cutoff | Comparison | Δ ROC-AUC | 95% CI | p-value |\n| :---: | :--- | :---: | :---: | :---: |\n"
    for _, r in comps.sort_values(["vs", "test_cutoff"]).iterrows():
        md += f"| {r['test_cutoff']} | LightGBM − {r['vs']} | {r['diff']:+.4f} | [{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['p_value']:.3f} |\n"
    (REPORTS_DIR / "backtest_summary.md").write_text(md, encoding="utf-8")


if __name__ == "__main__":
    run_backtest()
