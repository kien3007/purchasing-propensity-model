"""
Multi-stage feature selection over the full candidate pool (200 point-in-time features).

Every feature competes on equal terms: no group is kept by default. Every decision uses the train and
validation cutoffs; the OOT test cutoffs are never used.
1. Statistical filter (train cutoffs only, no model):
   a. drop near-constant features (most frequent value > CONST_SHARE of rows);
   b. near-duplicates: walk the features by mutual information with the label (highest first) and
      drop any feature whose |Spearman rho| with an already-kept feature exceeds CORR_LIMIT.
2. Model ranking: LightGBM on the filtered set, features ranked by tree gain (mean of 3 seeds).
3. Top-k curve: validation ROC-AUC (mean of 3 seeds) of the top-k features, k in K_GRID. Differences
   smaller than TOLERANCE (about twice the seed noise) are not meaningful, so the SMALLEST k whose
   score is within TOLERANCE of the best k is kept.
4. Refinement: permutation importance of that set on the validation cutoffs (PERM_REPEATS shuffles).
   A feature is kept only if its mean drop in ROC-AUC is clearly above zero (mean - 2 x standard error
   > 0). The smaller set replaces the top-k set only if its validation ROC-AUC stays within TOLERANCE
   of the best top-k score.
The chosen set is confirmed against the whole pool on the 7-fold rolling backtest on BOTH ROC-AUC and
Brier Skill Score (paired bootstrap per fold). Folds up to day 592 overlap the validation cutoffs used
for selection, so the clean confirmation is the folds after the validation period (620/648/676).

The production model uses the chosen set (src/features/production.py: SELECTED_FEATURES).

Usage:  python -m src.experiments.feature_selection
Output: docs/reports/experiments/feature_selection.{csv,md}, feature_selection_stages.csv,
        feature_selection_backtest.{csv,md}, feature_importance_all.csv
"""
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score

from src.config.settings import time_config
from src.evaluation.statistics import METRICS, brier_skill_score, paired_bootstrap_test
from src.experiments.common import EXP_DIR, Dataset, categorical, fold_cutoffs, md_table, save, setup_logging
from src.features.feature_builder import group_of
from src.models.trainer import LightGBMPropensityModel
from src.pipelines.backtest import TEST_CUTOFFS

logger = logging.getLogger("experiments.feature_selection")
SEEDS = [0, 1, 2]
K_GRID = [10, 15, 20, 25, 30, 35, 40, 50, 60, 75, 100, 125, 150]
CONST_SHARE = 0.99
CORR_LIMIT = 0.95
SAMPLE_ROWS = 40_000       # rows (train cutoffs) used for mutual information and rank correlation
PERM_REPEATS = 5
TOLERANCE = 0.0002         # 'as good as the best' on validation, ~2x the seed noise of validation ROC-AUC
CLEAN_FOLDS = [T for T in TEST_CUTOFFS if T > max(time_config.val_cutoffs)]


def fit(cols, Xtr, ytr, Xva, yva, seed=0):
    return LightGBMPropensityModel(random_state=seed).fit(Xtr[cols], ytr, Xva[cols], yva,
                                                          categorical_features=categorical(Xtr, cols))


def val_auc(cols, Xtr, ytr, Xva, yva):
    s = [roc_auc_score(yva, fit(cols, Xtr, ytr, Xva, yva, seed).predict_proba(Xva[cols])[:, 1]) for seed in SEEDS]
    return float(np.mean(s)), float(np.std(s))


def statistical_filter(Xtr, ytr):
    cols = list(Xtr.columns)
    cats = categorical(Xtr, cols)
    top_share = pd.Series({c: Xtr[c].value_counts(normalize=True, dropna=False).iloc[0] for c in cols})
    const = [c for c in cols if top_share[c] > CONST_SHARE]

    sample = Xtr.sample(n=min(SAMPLE_ROWS, len(Xtr)), random_state=0)
    ys = ytr.loc[sample.index]
    X = pd.DataFrame(index=sample.index)
    for c in cols:
        X[c] = sample[c].cat.codes if c in cats else sample[c].astype(float).fillna(sample[c].astype(float).median())
    mi = pd.Series(mutual_info_classif(X[cols], ys, discrete_features=[c in cats for c in cols], random_state=0),
                   index=cols)

    nums = [c for c in cols if c not in cats and c not in const]
    rho = sample[nums].astype(float).corr(method="spearman").abs()
    kept, dropped_dup = [], {}
    for c in mi.sort_values(ascending=False).index:
        if c in const:
            continue
        if c in nums:
            twin = next((k for k in kept if k in nums and rho.loc[c, k] > CORR_LIMIT), None)
            if twin is not None:
                dropped_dup[c] = twin
                continue
        kept.append(c)
    kept = [c for c in cols if c in kept]  # original order
    info = pd.DataFrame({"group": [group_of(c) for c in cols], "mutual_info": mi, "top_value_share": top_share,
                         "stage1": ["near-constant" if c in const else f"duplicate of {dropped_dup[c]}"
                                    if c in dropped_dup else "kept" for c in cols]}, index=cols)
    return kept, info


def permutation_drops(model, cols, Xva, yva):
    base = roc_auc_score(yva, model.predict_proba(Xva[cols])[:, 1])
    rng = np.random.default_rng(0)
    out = {}
    for c in cols:
        drops = []
        for _ in range(PERM_REPEATS):
            Xp = Xva[cols].copy()
            Xp[c] = Xp[c].iloc[rng.permutation(len(Xp))].set_axis(Xp.index)  # keeps the dtype (categoricals)
            drops.append(base - roc_auc_score(yva, model.predict_proba(Xp)[:, 1]))
        out[c] = (float(np.mean(drops)), float(np.std(drops, ddof=1) / np.sqrt(PERM_REPEATS)))
    return pd.DataFrame(out, index=["drop", "se"]).T


class _Recorder:
    """Scores candidate sets on validation (mean of SEEDS) and keeps one row per scored set."""

    def __init__(self, Xtr, ytr, Xva, yva):
        self.data = (Xtr, ytr, Xva, yva)
        self.rows = []

    def record(self, stage, name, cols):
        auc, sd = val_auc(cols, *self.data)
        self.rows.append({"stage": stage, "config": name, "n_features": len(cols), "val_roc_auc": auc,
                          "val_roc_auc_seed_std": sd, "features": list(cols)})
        logger.info(f"{stage:<22} {name:<30} n={len(cols):3d}  val AUC {auc:.4f} (seed std {sd:.4f})")
        return auc


def rank_by_gain(cols, Xtr, ytr, Xva, yva) -> pd.Series:
    """Stage 2: LightGBM tree gain on `cols`, mean over SEEDS, highest first."""
    gains = [pd.Series(fit(cols, Xtr, ytr, Xva, yva, s).model.booster_.feature_importance("gain"), index=cols)
             for s in SEEDS]
    return pd.concat(gains, axis=1).mean(axis=1).sort_values(ascending=False)


def topk_stage(rec: _Recorder, gain: pd.Series, n_filtered: int):
    """Stage 3: score the top-k sets; keep the smallest k within TOLERANCE of the best. Returns (row, best AUC)."""
    for k in [k for k in K_GRID if k < n_filtered]:
        rec.record("3. top-k by gain", f"top {k}", list(gain.index[:k]))
    topk = pd.DataFrame([r for r in rec.rows if r["stage"].startswith("3.")])
    best_auc = float(topk["val_roc_auc"].max())
    compact = topk[topk["val_roc_auc"] >= best_auc - TOLERANCE].sort_values("n_features").iloc[0]
    logger.info(f"Stage 3: best top-k {best_auc:.4f}; smallest set within {TOLERANCE}: {compact['config']}")
    return compact, best_auc


def refine_stage(rec: _Recorder, compact, best_auc, Xtr, ytr, Xva, yva):
    """Stage 4: keep features whose shuffling clearly lowers validation ROC-AUC (mean - 2 SE > 0)."""
    cols_k = list(compact["features"])
    perm = permutation_drops(fit(cols_k, Xtr, ytr, Xva, yva, 0), cols_k, Xva, yva)
    perm["clearly_helps"] = perm["drop"] - 2 * perm["se"] > 0
    refined = [c for c in cols_k if perm.loc[c, "clearly_helps"]]
    logger.info(f"Stage 4: {len(cols_k)} -> {len(refined)} features whose shuffling clearly lowers validation ROC-AUC")
    refined_auc = rec.record("4. permutation refine", f"{compact['config']} minus non-helpful", refined)
    accepted = refined_auc >= best_auc - TOLERANCE and len(refined) < len(cols_k)
    return perm, refined, refined_auc, accepted


def main():
    setup_logging()
    ds = Dataset(extended=True)
    Xtr, ytr = ds.build(time_config.train_cutoffs)
    Xva, yva = ds.build(time_config.val_cutoffs)
    all_cols = list(Xtr.columns)
    logger.info(f"Candidate pool: {len(all_cols)} features")
    rec = _Recorder(Xtr, ytr, Xva, yva)
    all_auc = rec.record("baseline", f"all ({len(all_cols)})", all_cols)

    filtered, info = statistical_filter(Xtr, ytr)
    logger.info(f"Stage 1: {len(all_cols)} -> {len(filtered)} ({_count(info, 'near-constant')} near-constant, "
                f"{_count(info, 'duplicate')} near-duplicates)")
    rec.record("1. statistical filter", f"filtered ({len(filtered)})", filtered)
    gain = rank_by_gain(filtered, Xtr, ytr, Xva, yva)
    compact, best_auc = topk_stage(rec, gain, len(filtered))
    perm, refined, refined_auc, accepted = refine_stage(rec, compact, best_auc, Xtr, ytr, Xva, yva)

    res = pd.DataFrame(rec.rows)
    res["delta_vs_all"] = res["val_roc_auc"] - all_auc
    chosen = res.iloc[-1] if accepted else res[res["config"] == compact["config"]].iloc[0]
    out = _Outcome(res, info, gain, perm, compact, chosen, all_cols, all_auc, filtered, best_auc,
                   refined, refined_auc, accepted)
    write_selection_reports(out)
    backtest_chosen(ds, list(chosen["features"]), all_cols, chosen["config"], gain)


@dataclass
class _Outcome:
    """Everything the selection reports need from the four stages."""
    res: pd.DataFrame
    info: pd.DataFrame
    gain: pd.Series
    perm: pd.DataFrame
    compact: pd.Series
    chosen: pd.Series
    all_cols: list
    all_auc: float
    filtered: list
    best_auc: float
    refined: list
    refined_auc: float
    accepted: bool


def _count(info, label) -> int:
    return int(info["stage1"].str.startswith(label).sum())


def write_selection_reports(o: "_Outcome"):
    res, info, gain, perm, compact, chosen = o.res, o.info, o.gain, o.perm, o.compact, o.chosen
    all_cols, all_auc, filtered, best_auc = o.all_cols, o.all_auc, o.filtered, o.best_auc
    refined, refined_auc, accepted = o.refined, o.refined_auc, o.accepted
    imp = gain.rename("gain").to_frame()
    imp["share_pct"] = imp["gain"] / imp["gain"].sum() * 100
    imp["group"] = [group_of(f) for f in imp.index]
    imp["permutation_drop"] = imp.index.map(perm["drop"])
    imp.to_csv(EXP_DIR / "feature_importance_all.csv")
    info["gain_rank"] = info.index.map(gain.rank(ascending=False))
    info["permutation_drop"] = info.index.map(perm["drop"])
    info["permutation_se"] = info.index.map(perm["se"])
    info["chosen"] = info.index.isin(chosen["features"])
    info.to_csv(EXP_DIR / "feature_selection_stages.csv")

    n_const, n_dup = _count(info, "near-constant"), _count(info, "duplicate")
    funnel = pd.DataFrame([
        {"step": "Pool", "n_features": len(all_cols), "val_roc_auc": all_auc, "rule": "every feature built"},
        {"step": "1. Statistical filter", "n_features": len(filtered),
         "val_roc_auc": res.loc[res["stage"].str.startswith("1."), "val_roc_auc"].iloc[0],
         "rule": f"drop {n_const} near-constant (> {CONST_SHARE:.0%} one value), {n_dup} near-duplicates (|rho| > {CORR_LIMIT})"},
        {"step": "2-3. Gain ranking + top-k", "n_features": int(compact["n_features"]), "val_roc_auc": compact["val_roc_auc"],
         "rule": f"smallest top-k within {TOLERANCE} of the best top-k ({best_auc:.4f})"},
        {"step": "4. Permutation refine", "n_features": len(refined), "val_roc_auc": refined_auc,
         "rule": "keep features whose shuffling clearly lowers validation ROC-AUC (mean - 2 SE > 0)"
                 + ("" if accepted else "; rejected (score dropped beyond the tolerance)")},
        {"step": "Chosen", "n_features": int(chosen["n_features"]), "val_roc_auc": chosen["val_roc_auc"],
         "rule": f"`{chosen['config']}`"},
    ])
    funnel.to_csv(EXP_DIR / "feature_selection_funnel.csv", index=False)
    save(res.drop(columns="features"), "feature_selection",
         f"Multi-stage feature selection over {len(all_cols)} candidate features (validation cutoffs)",
         f"All {len(all_cols)} features: {all_auc:.4f}. **Chosen**: `{chosen['config']}` ({int(chosen['n_features'])} features, "
         f"{chosen['val_roc_auc']:.4f}, {chosen['delta_vs_all']:+.4f} vs all). Seed noise of validation ROC-AUC: "
         f"{res['val_roc_auc_seed_std'].median():.4f} (median std over 3 seeds); tolerance {TOLERANCE}.\n\n"
         "### Selection funnel\n\n" + md_table(funnel) +
         "\n\nTop 35 features by gain (LightGBM on the filtered set, mean of 3 seeds):\n\n" +
         md_table(imp.head(35), index=True, digits=4))


def backtest_chosen(ds, chosen_cols, all_cols, chosen_name, gain):
    """7-fold rolling backtest of the chosen set vs the whole pool (paired bootstrap per fold)."""
    sets = {"chosen": chosen_cols, "all": all_cols}
    rows = []
    for T in TEST_CUTOFFS:
        train, val = fold_cutoffs(T)
        Xa, ya = ds.build(train)
        Xb, yb = ds.build(val)
        Xc, yc = ds.build([T])
        y = yc.to_numpy()
        p = {name: fit(cols, Xa, ya, Xb, yb).predict_proba(Xc[cols])[:, 1] for name, cols in sets.items()}
        row = {"test_cutoff": T, "clean_fold": T in CLEAN_FOLDS}
        for name in sets:
            row[f"auc_{name}"] = roc_auc_score(y, p[name])
            row[f"bss_{name}"] = brier_skill_score(y, p[name])
        t = paired_bootstrap_test(y, p["chosen"], p["all"], METRICS["roc_auc"], n_boot=500)
        row.update({"delta": t["diff"], "ci_low": t["ci_low"], "ci_high": t["ci_high"]})
        rows.append(row)
        logger.info(f"fold {T}: chosen - all {row['delta']:+.4f} [{row['ci_low']:+.4f}, {row['ci_high']:+.4f}]")
    bt = pd.DataFrame(rows)
    clean = bt[bt["clean_fold"]]
    within = int(((bt["ci_low"] <= 0) & (bt["ci_high"] >= 0)).sum())
    save(bt, "feature_selection_backtest",
         f"Backtest: chosen `{chosen_name}` ({len(chosen_cols)} features) vs all {len(all_cols)} features",
         f"- ROC-AUC: chosen {bt['auc_chosen'].mean():.4f} vs all {bt['auc_all'].mean():.4f} "
         f"(mean difference {bt['delta'].mean():+.4f}; chosen better in {(bt['delta'] > 0).sum()}/7 folds, "
         f"clean folds {(clean['delta'] > 0).sum()}/3; 95% CI contains 0 in {within}/7 folds)\n"
         f"- Brier Skill Score: chosen {bt['bss_chosen'].mean():.4f} vs all {bt['bss_all'].mean():.4f}\n\n"
         f"Clean folds (after the validation period): {CLEAN_FOLDS}.\n\n"
         f"Chosen features ({len(chosen_cols)}): {', '.join(f'`{c}`' for c in gain.index if c in chosen_cols)}")
    from src.features.production import SELECTED_FEATURES
    if set(chosen_cols) != set(SELECTED_FEATURES):
        logger.warning("Chosen set differs from SELECTED_FEATURES in src/features/production.py -- update it.")


if __name__ == "__main__":
    main()
