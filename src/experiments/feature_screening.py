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

import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_selection import mutual_info_classif

from src.config.settings import time_config
from src.experiments.common import EXP_DIR, Dataset, md_table, save, setup_logging
from src.features.feature_builder import group_of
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
    pairs = near_duplicate_pairs(Xtr, nums)
    res = screening_table(Xtr, ytr, cols, cats, nums)
    notes, summary = screening_notes(res, pairs, len(Xtr))
    save(res, "feature_screening", "Statistical screening of the candidate features (train only)", notes)
    pairs.to_csv(EXP_DIR / "feature_screening_pairs.csv", index=False)
    logger.info(summary)


def near_duplicate_pairs(Xtr, nums) -> pd.DataFrame:
    """Numeric pairs with |Spearman rho| > CORR_LIMIT, flagged by whether each member is in the selected set."""
    rho = Xtr[nums].corr(method="spearman")
    pairs = [{"feature_a": a, "feature_b": b, "spearman": rho.loc[a, b],
              "a_selected": a in SELECTED_FEATURES, "b_selected": b in SELECTED_FEATURES}
             for i, a in enumerate(nums) for b in nums[i + 1:]
             if pd.notna(rho.loc[a, b]) and abs(rho.loc[a, b]) > CORR_LIMIT]
    return pd.DataFrame(pairs, columns=["feature_a", "feature_b", "spearman", "a_selected", "b_selected"])


def screening_table(Xtr, ytr, cols, cats, nums) -> pd.DataFrame:
    """Per feature: group, mutual information with the label, most frequent value share, gain rank."""
    X = pd.DataFrame(index=Xtr.index)
    for c in nums:   # numeric: median-imputed; categorical: integer codes, treated as discrete
        X[c] = Xtr[c].astype(float).fillna(Xtr[c].astype(float).median())
    for c in cats:
        X[c] = Xtr[c].cat.codes
    mi = mutual_info_classif(X[cols], ytr, discrete_features=[c in cats for c in cols], random_state=0)
    res = pd.DataFrame({"feature": cols, "group": [group_of(c) for c in cols], "mutual_info": mi,
                        "top_value_share": [Xtr[c].value_counts(normalize=True, dropna=False).iloc[0] for c in cols],
                        "selected": [c in SELECTED_FEATURES for c in cols]})
    gain = pd.read_csv(EXP_DIR / "feature_importance_all.csv", index_col=0)["gain"]
    res["gain"] = res["feature"].map(gain)
    res["mi_rank"] = res["mutual_info"].rank(ascending=False, method="min").astype(int)
    res["gain_rank"] = res["gain"].rank(ascending=False, method="min").astype("Int64")  # NaN: dropped by the statistical filter
    return res.sort_values("mi_rank")


def screening_notes(res, pairs, n_rows):
    ranked = res.dropna(subset=["gain_rank"])
    rank_rho = spearmanr(ranked["mi_rank"], ranked["gain_rank"].astype(int)).statistic
    K = len(SELECTED_FEATURES)
    overlap = len(set(res.nsmallest(K, "mi_rank")["feature"]) & set(SELECTED_FEATURES))
    const = res[res["top_value_share"] > CONST_SHARE]

    def n_pairs(mask):
        return int(mask.sum()) if len(pairs) else 0

    notes = (
        f"Train cutoffs only ({n_rows:,} rows, {len(res)} features). Reported for transparency; "
        "the model-based selection is what decides the production set.\n\n"
        f"- Near-constant (most frequent value > {CONST_SHARE:.0%}): {len(const)} features"
        f"{': ' + ', '.join(f'`{c}`' for c in const['feature']) if len(const) else ''}.\n"
        f"- Near-duplicate pairs (|Spearman| > {CORR_LIMIT}): {len(pairs)}; both members selected in "
        f"{n_pairs(pairs['a_selected'] & pairs['b_selected'])}, one member in "
        f"{n_pairs(pairs['a_selected'] ^ pairs['b_selected'])}, none in "
        f"{n_pairs(~pairs['a_selected'] & ~pairs['b_selected'])}.\n"
        f"- Agreement between the mutual-information ranking and the LightGBM gain ranking: "
        f"Spearman {rank_rho:.2f}; the top {K} by mutual information share {overlap}/{K} features with the selected set.\n\n"
        "### Near-duplicate pairs\n\n" + (md_table(pairs, digits=3) if len(pairs) else "None.") +
        "\n\n### Ranking by mutual information (all features)\n"
    )
    return notes, f"rank agreement {rank_rho:.2f}, overlap {overlap}/{K}, pairs {len(pairs)}, near-constant {len(const)}"


if __name__ == "__main__":
    main()
