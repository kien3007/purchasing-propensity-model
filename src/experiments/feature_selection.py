"""
Multi-stage feature selection over the full candidate pool (27 core + 173 research features = 200).

Every decision uses the train and validation cutoffs; the OOT test cutoffs are never used.
1. Statistical filter (train cutoffs only, no model):
   a. drop near-constant features (most frequent value > CONST_SHARE of rows);
   b. near-duplicates: walk the features by mutual information with the label (highest first) and
      drop any feature whose |Spearman rho| with an already-kept feature exceeds CORR_LIMIT.
2. Model ranking: LightGBM on the filtered set, features ranked by tree gain (mean of 3 seeds).
3. Top-k curve: validation ROC-AUC (mean of 3 seeds) of the top-k features, k in K_GRID.
4. Refinement: permutation importance of the best top-k set on the validation cutoffs; features whose
   shuffling does not lower validation ROC-AUC are dropped, and the smaller set is kept only if its
   validation ROC-AUC is not lower (within TOLERANCE).
Chosen set = the best candidate on validation. It is confirmed against the 27 core features and the
whole pool on the 7-fold rolling backtest on BOTH ROC-AUC and Brier Skill Score (paired bootstrap per
fold). Folds up to day 592 overlap the validation cutoffs used for selection, so the clean confirmation
is the folds after the validation period (620/648/676).

The production model uses the chosen set (src/features/production.py: SELECTED_FEATURES).

Usage:  python -m src.experiments.feature_selection
Output: docs/reports/experiments/feature_selection.{csv,md}, feature_selection_stages.csv,
        feature_selection_backtest.{csv,md}, feature_importance_all.csv
"""
import logging

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import roc_auc_score

from src.config.settings import time_config
from src.evaluation.statistics import METRICS, brier_skill_score, paired_bootstrap_test
from src.experiments.common import EXP_DIR, Dataset, categorical, core_columns, fold_cutoffs, md_table, save, setup_logging
from src.features.feature_builder import FEATURE_GROUPS
from src.models.trainer import LightGBMPropensityModel
from src.pipelines.backtest import TEST_CUTOFFS

logger = logging.getLogger("experiments.feature_selection")
SEEDS = [0, 1, 2]
K_GRID = [10, 15, 20, 27, 35, 50, 75, 100, 125, 150]
CONST_SHARE = 0.99
CORR_LIMIT = 0.95
SAMPLE_ROWS = 40_000       # rows (train cutoffs) used for mutual information and rank correlation
PERM_REPEATS = 3
TOLERANCE = 0.0002         # 'not lower' on validation, ~2x the seed noise of validation ROC-AUC
CLEAN_FOLDS = [T for T in TEST_CUTOFFS if T > max(time_config.val_cutoffs)]


def group_of(f):
    return next((g for g, c in FEATURE_GROUPS.items() if f in c), "core")


def fit(cols, Xtr, ytr, Xva, yva, seed=0):
    return LightGBMPropensityModel(random_state=seed).fit(Xtr[cols], ytr, Xva[cols], yva,
                                                          categorical_features=categorical(Xtr, cols))


def val_auc(cols, Xtr, ytr, Xva, yva):
    return float(np.mean([roc_auc_score(yva, fit(cols, Xtr, ytr, Xva, yva, s).predict_proba(Xva[cols])[:, 1])
                          for s in SEEDS]))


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


def main():
    setup_logging()
    ds = Dataset(extended=True)
    Xtr, ytr = ds.build(time_config.train_cutoffs)
    Xva, yva = ds.build(time_config.val_cutoffs)
    all_cols = list(Xtr.columns)
    core = core_columns(Xtr)
    logger.info(f"Candidate pool: {len(all_cols)} features ({len(core)} core + {len(all_cols) - len(core)} research)")

    rows = []

    def record(stage, name, cols):
        auc = val_auc(cols, Xtr, ytr, Xva, yva)
        rows.append({"stage": stage, "config": name, "n_features": len(cols), "val_roc_auc": auc, "features": list(cols)})
        logger.info(f"{stage:<22} {name:<28} n={len(cols):3d}  val AUC {auc:.4f}")
        return auc

    core_auc = record("baseline", f"core ({len(core)})", core)
    record("baseline", f"all ({len(all_cols)})", all_cols)

    # 1. statistical filter
    filtered, info = statistical_filter(Xtr, ytr)
    n_const = int((info["stage1"] == "near-constant").sum())
    n_dup = int(info["stage1"].str.startswith("duplicate").sum())
    logger.info(f"Stage 1: {len(all_cols)} -> {len(filtered)} ({n_const} near-constant, {n_dup} near-duplicates)")
    record("1. statistical filter", f"filtered ({len(filtered)})", filtered)

    # 2. model ranking on the filtered set (mean gain over seeds)
    gains = [pd.Series(fit(filtered, Xtr, ytr, Xva, yva, s).model.booster_.feature_importance("gain"), index=filtered)
             for s in SEEDS]
    gain = pd.concat(gains, axis=1).mean(axis=1).sort_values(ascending=False)

    # 3. top-k curve
    for k in [k for k in K_GRID if k < len(filtered)]:
        record("3. top-k by gain", f"top {k}", list(gain.index[:k]))
    topk = pd.DataFrame([r for r in rows if r["stage"].startswith("3.")])
    best_k = topk.loc[topk["val_roc_auc"].idxmax()]

    # 4. permutation refinement of the best top-k set (validation cutoffs)
    cols_k = list(best_k["features"])
    m = fit(cols_k, Xtr, ytr, Xva, yva, 0)
    base = roc_auc_score(yva, m.predict_proba(Xva[cols_k])[:, 1])
    rng = np.random.default_rng(0)
    perm = {}
    for c in cols_k:
        drops = []
        for _ in range(PERM_REPEATS):
            Xp = Xva[cols_k].copy()
            Xp[c] = Xp[c].iloc[rng.permutation(len(Xp))].set_axis(Xp.index)  # keeps the dtype (categoricals)
            drops.append(base - roc_auc_score(yva, m.predict_proba(Xp)[:, 1]))
        perm[c] = float(np.mean(drops))
    perm = pd.Series(perm).sort_values(ascending=False)
    refined = [c for c in cols_k if perm[c] > 0]
    logger.info(f"Stage 4: {len(cols_k)} -> {len(refined)} features with positive permutation importance")
    refined_auc = record("4. permutation refine", f"top {int(best_k['n_features'])} minus non-helpful", refined)

    res = pd.DataFrame(rows)
    res["delta_vs_core"] = res["val_roc_auc"] - core_auc
    chosen = (res.iloc[-1] if refined_auc >= best_k["val_roc_auc"] - TOLERANCE else
              res[res["config"] == best_k["config"]].iloc[0])

    imp = gain.rename("gain").to_frame()
    imp["share_pct"] = imp["gain"] / imp["gain"].sum() * 100
    imp["group"] = [group_of(f) for f in imp.index]
    imp["permutation_drop"] = imp.index.map(perm)
    imp.to_csv(EXP_DIR / "feature_importance_all.csv")
    info["gain_rank"] = info.index.map(gain.rank(ascending=False))
    info["permutation_drop"] = info.index.map(perm)
    info["chosen"] = info.index.isin(chosen["features"])
    info.to_csv(EXP_DIR / "feature_selection_stages.csv")

    funnel = pd.DataFrame([
        {"step": "Pool", "n_features": len(all_cols), "rule": "27 core + 173 research"},
        {"step": "1. Statistical filter", "n_features": len(filtered),
         "rule": f"drop {n_const} near-constant (> {CONST_SHARE:.0%} one value), {n_dup} near-duplicates (|rho| > {CORR_LIMIT})"},
        {"step": "2-3. Gain ranking + top-k", "n_features": int(best_k["n_features"]),
         "rule": f"best top-k on validation ({best_k['val_roc_auc']:.4f})"},
        {"step": "4. Permutation refine", "n_features": len(refined),
         "rule": f"keep features whose shuffling lowers validation ROC-AUC ({refined_auc:.4f})"},
        {"step": "Chosen", "n_features": int(chosen["n_features"]), "rule": f"`{chosen['config']}`"},
    ])
    save(res.drop(columns="features"), "feature_selection",
         f"Multi-stage feature selection over {len(all_cols)} candidate features (validation cutoffs)",
         f"Core: {core_auc:.4f}. **Chosen**: `{chosen['config']}` ({int(chosen['n_features'])} features, "
         f"{chosen['val_roc_auc']:.4f}, {chosen['delta_vs_core']:+.4f} vs core).\n\n"
         "### Selection funnel\n\n" + md_table(funnel) +
         "\n\nTop 35 features by gain (LightGBM on the filtered set, mean of 3 seeds):\n\n" +
         md_table(imp.head(35), index=True, digits=4))

    # backtest: chosen set vs core and vs the whole pool
    sets = {"core": core, "chosen": list(chosen["features"]), "all": all_cols}
    bt = []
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
        for name in ["chosen", "all"]:
            t = paired_bootstrap_test(y, p[name], p["core"], METRICS["roc_auc"], n_boot=500)
            row.update({f"delta_{name}": t["diff"], f"ci_low_{name}": t["ci_low"], f"ci_high_{name}": t["ci_high"]})
        bt.append(row)
        logger.info(f"fold {T}: chosen {row['delta_chosen']:+.4f}, all {row['delta_all']:+.4f} vs core")
    bt = pd.DataFrame(bt)
    clean = bt[bt["clean_fold"]]

    def line(name):
        return (f"- `{name}` ({len(sets[name])}): mean ROC-AUC {bt[f'auc_{name}'].mean():.4f} vs core "
                f"{bt['auc_core'].mean():.4f} (better in {(bt[f'delta_{name}'] > 0).sum()}/7 folds, clean folds "
                f"{(clean[f'delta_{name}'] > 0).sum()}/3; significant in {(bt[f'ci_low_{name}'] > 0).sum()}/7); "
                f"mean BSS {bt[f'bss_{name}'].mean():.4f} vs core {bt['bss_core'].mean():.4f}")

    save(bt, "feature_selection_backtest",
         f"Backtest: chosen `{chosen['config']}` and the whole pool vs core ({len(core)})",
         line("chosen") + "\n" + line("all") + f"\n\nClean folds (after the validation period): {CLEAN_FOLDS}.\n\n"
         f"Chosen features ({len(sets['chosen'])}): {', '.join(f'`{c}`' for c in gain.index if c in sets['chosen'])}")
    from src.features.production import SELECTED_FEATURES
    if set(sets["chosen"]) != set(SELECTED_FEATURES):
        logger.warning("Chosen set differs from SELECTED_FEATURES in src/features/production.py -- update it.")


if __name__ == "__main__":
    main()
