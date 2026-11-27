"""
Statistical screening of the 200 candidate features (model-free), computed on the TRAIN cutoffs only.

Reported for transparency; the selection (stage 1 of src/experiments/feature_selection.py) applies its own
filter with |rho| > 0.95. This report shows:
  1. near-constant features (most frequent value > 99% of rows);
  2. near-duplicate pairs (|Spearman rho| > 0.95);
  3. mutual information with the label, compared with the LightGBM tree-gain ranking
     used for the selection (rank agreement and overlap of the top sets).

Usage:  python -m src.experiments.feature_screening
Output: docs/reports/experiments/feature_screening.{csv,md}
"""
import logging

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_classif

from src.config.settings import time_config
from src.experiments.common import EXP_DIR, Dataset, md_table, save, setup_logging
from src.features.feature_builder import FEATURE_GROUPS
from src.features.production import SELECTED_FEATURES

logger = logging.getLogger("experiments.feature_screening")
CONST_SHARE = 0.99
CORR_LIMIT = 0.95


def main():
    setup_logging()
    Xtr, ytr = Dataset(extended=True).build(time_config.train_cutoffs)
    cols = list(Xtr.columns)
    cats = [c for c in cols if Xtr[c].dtype.name == "category"]
    nums = [c for c in cols if c not in cats]
    group = {c: next((g for g, f in FEATURE_GROUPS.items() if c in f), "core") for c in cols}

    # 1. near-constant
    top_share = {c: Xtr[c].value_counts(normalize=True, dropna=False).iloc[0] for c in cols}

    # 2. near-duplicate numeric pairs
    rho = Xtr[nums].corr(method="spearman")
    pairs = []
    for i, a in enumerate(nums):
        for b in nums[i + 1:]:
            r = rho.loc[a, b]
            if pd.notna(r) and abs(r) > CORR_LIMIT:
                pairs.append({"feature_a": a, "feature_b": b, "spearman": r,
                              "a_selected": a in SELECTED_FEATURES, "b_selected": b in SELECTED_FEATURES})
    pairs = pd.DataFrame(pairs, columns=["feature_a", "feature_b", "spearman", "a_selected", "b_selected"])

    # 3. mutual information with the label (numeric: median-imputed; categorical: integer codes, discrete)
    X = pd.DataFrame(index=Xtr.index)
    for c in nums:
        X[c] = Xtr[c].astype(float).fillna(Xtr[c].astype(float).median())
    for c in cats:
        X[c] = Xtr[c].cat.codes
    mi = mutual_info_classif(X[cols], ytr, discrete_features=[c in cats for c in cols], random_state=0)

    res = pd.DataFrame({"feature": cols, "group": [group[c] for c in cols], "mutual_info": mi,
                        "top_value_share": [top_share[c] for c in cols],
                        "selected": [c in SELECTED_FEATURES for c in cols]})
    gain = pd.read_csv(EXP_DIR / "feature_importance_all.csv", index_col=0)["gain"]
    res["gain"] = res["feature"].map(gain)
    res["mi_rank"] = res["mutual_info"].rank(ascending=False).astype(int)
    res["gain_rank"] = res["gain"].rank(ascending=False).astype("Int64")  # NaN: dropped by the statistical filter
    res = res.sort_values("mi_rank")

    ranked = res.dropna(subset=["gain_rank"])
    rank_rho = spearmanr(ranked["mi_rank"], ranked["gain_rank"].astype(int)).statistic
    K = len(SELECTED_FEATURES)
    top_mi_75 = set(res.nsmallest(K, "mi_rank")["feature"])
    overlap = len(top_mi_75 & set(SELECTED_FEATURES))
    const = res[res["top_value_share"] > CONST_SHARE]

    notes = (
        f"Train cutoffs only ({len(Xtr):,} rows, {len(cols)} features). Reported for transparency; "
        "the model-based selection is what decides the production set.\n\n"
        f"- Near-constant (most frequent value > {CONST_SHARE:.0%}): {len(const)} features"
        f"{': ' + ', '.join(f'`{c}`' for c in const['feature']) if len(const) else ''}.\n"
        f"- Near-duplicate pairs (|Spearman| > {CORR_LIMIT}): {len(pairs)}; both members selected in "
        f"{int((pairs['a_selected'] & pairs['b_selected']).sum()) if len(pairs) else 0}, one member in "
        f"{int((pairs['a_selected'] ^ pairs['b_selected']).sum()) if len(pairs) else 0}, none in "
        f"{int((~pairs['a_selected'] & ~pairs['b_selected']).sum()) if len(pairs) else 0}.\n"
        f"- Agreement between the mutual-information ranking and the LightGBM gain ranking: "
        f"Spearman {rank_rho:.2f}; the top {K} by mutual information share {overlap}/{K} features with the selected set.\n\n"
        "### Near-duplicate pairs\n\n" + (md_table(pairs, digits=3) if len(pairs) else "None.") +
        "\n\n### Ranking by mutual information (all features)\n"
    )
    save(res, "feature_screening", "Statistical screening of the candidate features (train only)", notes)
    pairs.to_csv(EXP_DIR / "feature_screening_pairs.csv", index=False)
    logger.info(f"rank agreement {rank_rho:.2f}, overlap {overlap}/75, pairs {len(pairs)}, near-constant {len(const)}")


if __name__ == "__main__":
    main()
