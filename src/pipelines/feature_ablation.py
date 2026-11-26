"""
Feature-Group Ablation Study.

Compares the core (production) features against the core set plus each EDA-driven
feature group in FEATURE_GROUPS (and all groups together), for LightGBM
(averaged over several seeds) and Logistic Regression.

Decisions are made on the validation cutoffs; test-set numbers are reported
for transparency only, so that feature selection does not peek at the test set.

Usage:
    python -m src.pipelines.feature_ablation
Outputs:
    docs/reports/feature_ablation.md
    docs/reports/feature_ablation.csv
"""
import logging
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from src.config.settings import REPORTS_DIR, time_config
from src.data.loader import DataLoader, build_household_category_days, build_household_department_days
from src.features.feature_builder import FEATURE_GROUPS, PointInTimeFeatureExtractor
from src.models.baselines import LogisticRegressionBaseline
from src.models.trainer import LightGBMPropensityModel
from src.pipelines.train_pipeline import build_dataset_for_cutoffs

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("FeatureAblation")

SEEDS = [0, 1, 2]


def brier_skill_score(y: np.ndarray, p: np.ndarray) -> float:
    ref = brier_score_loss(y, np.full(len(y), y.mean()))
    return float(1.0 - brier_score_loss(y, p) / ref)


def evaluate_config(
    feat_cols: List[str],
    cat_cols: List[str],
    data: Dict[str, pd.DataFrame],
) -> Dict[str, float]:
    Xtr, ytr, Xva, yva, Xte, yte = (data[k] for k in ["Xtr", "ytr", "Xva", "yva", "Xte", "yte"])
    cats = [c for c in feat_cols if c in cat_cols]

    val_auc, test_auc, val_bss, test_bss = [], [], [], []
    for seed in SEEDS:
        m = LightGBMPropensityModel(random_state=seed)
        m.fit(Xtr[feat_cols], ytr, Xva[feat_cols], yva, categorical_features=cats)
        pv = m.predict_proba(Xva[feat_cols])[:, 1]
        pt = m.predict_proba(Xte[feat_cols])[:, 1]
        val_auc.append(roc_auc_score(yva, pv))
        test_auc.append(roc_auc_score(yte, pt))
        val_bss.append(brier_skill_score(yva.values, pv))
        test_bss.append(brier_skill_score(yte.values, pt))

    lr = LogisticRegressionBaseline().fit(Xtr[feat_cols], ytr)  # numeric + one-hot categoricals
    return {
        "n_features": len(feat_cols),
        "lgb_val_auc": float(np.mean(val_auc)),
        "lgb_val_auc_std": float(np.std(val_auc)),
        "lgb_val_bss": float(np.mean(val_bss)),
        "lgb_test_auc": float(np.mean(test_auc)),
        "lgb_test_bss": float(np.mean(test_bss)),
        "lr_val_auc": float(roc_auc_score(yva, lr.predict_proba(Xva[feat_cols])[:, 1])),
        "lr_test_auc": float(roc_auc_score(yte, lr.predict_proba(Xte[feat_cols])[:, 1])),
    }


def run_ablation() -> pd.DataFrame:
    logger.info("=== Starting Feature-Group Ablation ===")
    raw = DataLoader.load_all()
    baskets = DataLoader.build_trip_level_baskets(raw["transactions"], raw["products"])
    campaigns = raw["campaigns"].merge(raw["campaign_desc"], on="CAMPAIGN", how="inner")

    extractor = PointInTimeFeatureExtractor(
        baskets_df=baskets,
        campaigns_df=campaigns,
        redemptions_df=raw["redemptions"],
        demographics_df=raw["demographics"],
        lookback_days=time_config.observation_window_days,
        household_dept_days_df=build_household_department_days(raw["transactions"], raw["products"]),
        causal_store_week_df=DataLoader.load_causal_store_week(),
        extended_features=True,
        household_category_days_df=build_household_category_days(raw["transactions"], raw["products"]),
    )
    Xtr, ytr, cols = build_dataset_for_cutoffs(extractor, baskets, time_config.train_cutoffs)
    Xva, yva, _ = build_dataset_for_cutoffs(extractor, baskets, time_config.val_cutoffs)
    Xte, yte, _ = build_dataset_for_cutoffs(extractor, baskets, time_config.test_cutoffs)
    data = {"Xtr": Xtr, "ytr": ytr, "Xva": Xva, "yva": yva, "Xte": Xte, "yte": yte}

    new_cols = [c for group in FEATURE_GROUPS.values() for c in group]
    core_cols = [c for c in cols if c not in new_cols]
    cat_cols = [c for c in cols if Xtr[c].dtype.name == "category"]

    configs = {f"core ({len(core_cols)})": core_cols}
    configs.update({f"core + {g}": core_cols + gcols for g, gcols in FEATURE_GROUPS.items()})
    configs[f"core + all groups ({len(cols)})"] = cols

    rows = []
    for name, fc in configs.items():
        logger.info(f"Evaluating config: {name} ({len(fc)} features)")
        rows.append({"config": name, **evaluate_config(fc, cat_cols, data)})
    res = pd.DataFrame(rows)
    core = res.iloc[0]
    res["delta_lgb_val_auc"] = res["lgb_val_auc"] - core["lgb_val_auc"]
    res["delta_lgb_test_auc"] = res["lgb_test_auc"] - core["lgb_test_auc"]

    # Why: how much of each new feature is already explained by frequency
    corr = (
        Xtr[new_cols + ["baskets_count_60d"]]
        .corr(method="spearman")["baskets_count_60d"]
        .drop("baskets_count_60d")
    )

    res.to_csv(REPORTS_DIR / "feature_ablation.csv", index=False)
    write_markdown(res, corr, REPORTS_DIR / "feature_ablation.md")
    logger.info(f"Saved ablation report to {REPORTS_DIR / 'feature_ablation.md'}")
    return res


def write_markdown(res: pd.DataFrame, corr: pd.Series, path: Path) -> None:
    core = res.iloc[0]
    md = f"""# Feature-Group Ablation Report

Core model: the {int(core['n_features'])} production features. Each row adds one EDA-driven feature group
(`FEATURE_GROUPS` in `src/features/feature_builder.py`). LightGBM metrics are the
mean over {len(SEEDS)} seeds. **Decisions use the validation cutoffs
({time_config.val_cutoffs}); test cutoffs ({time_config.test_cutoffs}) are shown for transparency only.**

| Config | # Features | LGB Val ROC-AUC | Δ Val | LGB Val BSS | LGB Test ROC-AUC | Δ Test | LGB Test BSS | LR Val ROC-AUC | LR Test ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for _, r in res.iterrows():
        md += (
            f"| {r['config']} | {int(r['n_features'])} | {r['lgb_val_auc']:.4f} ± {r['lgb_val_auc_std']:.4f} | "
            f"{r['delta_lgb_val_auc']:+.4f} | {r['lgb_val_bss']:.3f} | {r['lgb_test_auc']:.4f} | "
            f"{r['delta_lgb_test_auc']:+.4f} | {r['lgb_test_bss']:.3f} | {r['lr_val_auc']:.4f} | {r['lr_test_auc']:.4f} |\n"
        )

    best = res.iloc[res["lgb_val_auc"].idxmax()]
    md += f"""
**Seed noise (std of LGB Val ROC-AUC on the core set): {core['lgb_val_auc_std']:.4f}.**
Best validation config: `{best['config']}` ({best['delta_lgb_val_auc']:+.4f} vs core).

## Spearman correlation of each new feature with `baskets_count_60d` (train set)

High correlation means the signal is largely already captured by the core frequency features.

| Feature | ρ with baskets_count_60d |
| :--- | :---: |
"""
    for feat, rho in corr.sort_values(key=np.abs, ascending=False).items():
        md += f"| `{feat}` | {rho:.3f} |\n"
    path.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    run_ablation()
