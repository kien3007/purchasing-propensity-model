"""
Feature-Group Ablation Study (leave one group out).

Starts from the full pool of 200 features and removes ONE group at a time (ALL_GROUPS in
src/features/feature_builder.py: the 27 features built first are grouped like every other group).
The drop in validation ROC-AUC shows how much each group carries that no other group can replace.
LightGBM is averaged over several seeds; Logistic Regression is reported alongside.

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
from src.data.loader import DataLoader
from src.features.feature_builder import ALL_GROUPS
from src.features.production import make_extractor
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


def evaluate_config(feat_cols: List[str], cat_cols: List[str], data: Dict[str, pd.DataFrame]) -> Dict[str, float]:
    Xtr, ytr, Xva, yva, Xte, yte = (data[k] for k in ["Xtr", "ytr", "Xva", "yva", "Xte", "yte"])
    cats = [c for c in feat_cols if c in cat_cols]

    val_auc, test_auc, val_bss = [], [], []
    for seed in SEEDS:
        m = LightGBMPropensityModel(random_state=seed)
        m.fit(Xtr[feat_cols], ytr, Xva[feat_cols], yva, categorical_features=cats)
        pv = m.predict_proba(Xva[feat_cols])[:, 1]
        pt = m.predict_proba(Xte[feat_cols])[:, 1]
        val_auc.append(roc_auc_score(yva, pv))
        test_auc.append(roc_auc_score(yte, pt))
        val_bss.append(brier_skill_score(yva.values, pv))

    lr = LogisticRegressionBaseline().fit(Xtr[feat_cols], ytr)  # numeric + one-hot categoricals
    return {
        "n_features": len(feat_cols),
        "lgb_val_auc": float(np.mean(val_auc)),
        "lgb_val_auc_std": float(np.std(val_auc)),
        "lgb_val_bss": float(np.mean(val_bss)),
        "lgb_test_auc": float(np.mean(test_auc)),
        "lr_val_auc": float(roc_auc_score(yva, lr.predict_proba(Xva[feat_cols])[:, 1])),
    }


def run_ablation() -> pd.DataFrame:
    logger.info("=== Starting Feature-Group Ablation (leave one group out) ===")
    raw = DataLoader.load_all()
    baskets = DataLoader.build_trip_level_baskets(raw["transactions"], raw["products"])
    extractor = make_extractor(raw, baskets)
    Xtr, ytr, cols = build_dataset_for_cutoffs(extractor, baskets, time_config.train_cutoffs)
    Xva, yva, _ = build_dataset_for_cutoffs(extractor, baskets, time_config.val_cutoffs)
    Xte, yte, _ = build_dataset_for_cutoffs(extractor, baskets, time_config.test_cutoffs)
    data = {"Xtr": Xtr, "ytr": ytr, "Xva": Xva, "yva": yva, "Xte": Xte, "yte": yte}
    cat_cols = [c for c in cols if Xtr[c].dtype.name == "category"]
    assert sorted(c for g in ALL_GROUPS.values() for c in g) == sorted(cols), "every feature must belong to one group"

    configs = {f"all ({len(cols)})": cols}
    configs.update({f"all - {g}": [c for c in cols if c not in gcols] for g, gcols in ALL_GROUPS.items()})

    rows = []
    for name, fc in configs.items():
        logger.info(f"Evaluating config: {name} ({len(fc)} features)")
        rows.append({"config": name, "group": name.replace("all - ", "") if name.startswith("all - ") else "",
                     **evaluate_config(fc, cat_cols, data)})
    res = pd.DataFrame(rows)
    full = res.iloc[0]
    res["group_size"] = res["group"].map(lambda g: len(ALL_GROUPS.get(g, [])))
    # positive = the score falls when the group is removed, i.e. the group carries information no other group has
    res["lgb_val_drop"] = full["lgb_val_auc"] - res["lgb_val_auc"]
    res["lgb_test_drop"] = full["lgb_test_auc"] - res["lgb_test_auc"]
    res["lr_val_drop"] = full["lr_val_auc"] - res["lr_val_auc"]

    res.to_csv(REPORTS_DIR / "feature_ablation.csv", index=False)
    write_markdown(res, REPORTS_DIR / "feature_ablation.md")
    logger.info(f"Saved ablation report to {REPORTS_DIR / 'feature_ablation.md'}")
    return res


def write_markdown(res: pd.DataFrame, path: Path) -> None:
    full = res.iloc[0]
    noise = full["lgb_val_auc_std"]
    groups = res.iloc[1:].sort_values("lgb_val_drop", ascending=False)
    md = f"""# Feature-Group Ablation Report (leave one group out)

Start: all {int(full['n_features'])} features (LightGBM validation ROC-AUC {full['lgb_val_auc']:.4f} ± {noise:.4f} over
{len(SEEDS)} seeds; Logistic {full['lr_val_auc']:.4f}). Each row removes ONE group (`ALL_GROUPS` in
`src/features/feature_builder.py`). **Drop** = full score minus score without the group: positive means the group
carries information that the other groups cannot replace. **Decisions use the validation cutoffs
({time_config.val_cutoffs[0]}..{time_config.val_cutoffs[-1]}); test cutoffs are shown for transparency only.**

| Removed group | # Features in group | LGB Val ROC-AUC | Drop (Val) | Drop (Test) | LR Drop (Val) |
| :--- | :---: | :---: | :---: | :---: | :---: |
"""
    for _, r in groups.iterrows():
        md += (f"| {r['group']} | {int(r['group_size'])} | {r['lgb_val_auc']:.4f} | {r['lgb_val_drop']:+.4f} | "
               f"{r['lgb_test_drop']:+.4f} | {r['lr_val_drop']:+.4f} |\n")
    clear = groups[groups["lgb_val_drop"] > 2 * noise]
    md += f"""
**Seed noise (std of LGB Val ROC-AUC on the full set): {noise:.4f}.** Groups whose removal lowers the score by more
than twice the noise: {', '.join(f'`{g}`' for g in clear['group']) or 'none'}.
"""
    path.write_text(md, encoding="utf-8")


if __name__ == "__main__":
    run_ablation()
