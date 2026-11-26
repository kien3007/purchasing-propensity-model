"""
Feature selection over the full candidate pool (27 core + 77 research features = 104).

All decisions use the validation cutoffs (508..592); the OOT test cutoffs are never used.
1. Importance ranking: LightGBM on all 104 features, top-k by tree gain, k in K_GRID.
2. Greedy forward group selection: start from the 27 core features and keep adding the research
   group with the largest validation gain while the gain exceeds MIN_GAIN.
3. Chosen set = the best candidate on validation. It is confirmed against the core set on the
   7-fold rolling backtest on BOTH ROC-AUC and Brier Skill Score (paired bootstrap per fold).
   For reference, the most compact set within TOLERANCE of the best ("compact") is backtested too:
   in the run of 2026-11-26 it ranked as well but had a worse Brier Skill Score than the core set.
   Folds up to day 592 overlap the validation cutoffs used for selection, so the clean confirmation
   is the folds after the validation period (620/648/676).

The production model uses the chosen set (src/features/production.py: SELECTED_FEATURES).

Usage:  python -m src.experiments.feature_selection
Output: docs/reports/experiments/feature_selection.{csv,md}, feature_selection_backtest.{csv,md}
"""
import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config.settings import time_config
from src.evaluation.statistics import METRICS, brier_skill_score, paired_bootstrap_test
from src.experiments.common import EXP_DIR, Dataset, categorical, core_columns, fold_cutoffs, md_table, save, setup_logging
from src.features.feature_builder import FEATURE_GROUPS
from src.models.trainer import LightGBMPropensityModel
from src.pipelines.backtest import TEST_CUTOFFS

logger = logging.getLogger("experiments.feature_selection")
SEEDS = [0, 1, 2]
K_GRID = [10, 15, 20, 27, 35, 50, 75]
MIN_GAIN = 0.0003          # ~3x the seed noise of validation ROC-AUC (0.0001); greedy stopping rule
TOLERANCE = 0.0002         # 'as good as the best' on validation (compact reference set)
CLEAN_FOLDS = [T for T in TEST_CUTOFFS if T > max(time_config.val_cutoffs)]


def val_auc(cols, Xtr, ytr, Xva, yva):
    cats = categorical(Xtr, cols)
    scores = []
    for s in SEEDS:
        m = LightGBMPropensityModel(random_state=s).fit(Xtr[cols], ytr, Xva[cols], yva, categorical_features=cats)
        scores.append(roc_auc_score(yva, m.predict_proba(Xva[cols])[:, 1]))
    return float(np.mean(scores))


def main():
    setup_logging()
    ds = Dataset(extended=True)
    Xtr, ytr = ds.build(time_config.train_cutoffs)
    Xva, yva = ds.build(time_config.val_cutoffs)
    all_cols = list(Xtr.columns)
    core = core_columns(Xtr)
    logger.info(f"Candidate pool: {len(all_cols)} features ({len(core)} core + {len(all_cols) - len(core)} research)")

    rows = []

    def record(method, name, cols):
        auc = val_auc(cols, Xtr, ytr, Xva, yva)
        rows.append({"method": method, "config": name, "n_features": len(cols), "val_roc_auc": auc, "features": cols})
        logger.info(f"{method:<12} {name:<40} n={len(cols):3d}  val AUC {auc:.4f}")
        return auc

    core_auc = record("baseline", "core (27)", core)
    record("baseline", f"all ({len(all_cols)})", all_cols)

    # 1. importance ranking on all features
    m = LightGBMPropensityModel(random_state=0).fit(Xtr, ytr, Xva, yva, categorical_features=categorical(Xtr, all_cols))
    gain = pd.Series(m.model.booster_.feature_importance("gain"), index=all_cols).sort_values(ascending=False)
    for k in K_GRID:
        record("top-k gain", f"top {k}", list(gain.index[:k]))

    # 2. greedy forward group selection from the core set
    selected, current, remaining = list(core), core_auc, dict(FEATURE_GROUPS)
    while remaining:
        trial = {g: val_auc(selected + cols, Xtr, ytr, Xva, yva) for g, cols in remaining.items()}
        best_g = max(trial, key=trial.get)
        logger.info(f"greedy step: best group {best_g} {trial[best_g] - current:+.4f}")
        if trial[best_g] - current < MIN_GAIN:
            break
        selected += remaining.pop(best_g)
        current = trial[best_g]
        rows.append({"method": "greedy", "config": f"core + ... + {best_g}", "n_features": len(selected),
                     "val_roc_auc": current, "features": list(selected)})

    res = pd.DataFrame(rows)
    res["delta_vs_core"] = res["val_roc_auc"] - core_auc
    best = res.loc[res["val_roc_auc"].idxmax()]
    near = res[res["val_roc_auc"] >= best["val_roc_auc"] - TOLERANCE]
    compact = near.loc[near["n_features"].idxmin()]
    chosen = best
    imp = gain.rename("gain").to_frame()
    imp["share_pct"] = imp["gain"] / imp["gain"].sum() * 100
    imp["group"] = [next((g for g, c in FEATURE_GROUPS.items() if f in c), "core") for f in imp.index]
    save(res.drop(columns="features"), "feature_selection",
         f"Feature selection over {len(all_cols)} candidate features (validation cutoffs)",
         f"Core: {core_auc:.4f}. Best on validation: `{best['config']}` ({int(best['n_features'])} features, "
         f"{best['val_roc_auc']:.4f}, {best['delta_vs_core']:+.4f}). **Chosen** = best. Compact reference (smallest set "
         f"within {TOLERANCE} of the best): `{compact['config']}` ({int(compact['n_features'])} features, "
         f"{compact['val_roc_auc']:.4f}, {compact['delta_vs_core']:+.4f}). Greedy threshold: {MIN_GAIN}.\n\n"
         "Top 35 features by gain (LightGBM on all candidates):\n\n" + md_table(imp.head(35), index=True, digits=1))
    imp.to_csv(EXP_DIR / "feature_importance_all.csv")

    # 3. backtest: chosen and best sets vs core
    sets = {"core": core, "chosen": list(chosen["features"]), "compact": list(compact["features"])}
    bt = []
    for T in TEST_CUTOFFS:
        train, val = fold_cutoffs(T)
        Xa, ya = ds.build(train)
        Xb, yb = ds.build(val)
        Xc, yc = ds.build([T])
        y = yc.to_numpy()
        p = {}
        for name, cols in sets.items():
            mm = LightGBMPropensityModel().fit(Xa[cols], ya, Xb[cols], yb, categorical_features=categorical(Xa, cols))
            p[name] = mm.predict_proba(Xc[cols])[:, 1]
        row = {"test_cutoff": T, "clean_fold": T in CLEAN_FOLDS}
        for name in sets:
            row[f"auc_{name}"] = roc_auc_score(y, p[name])
            row[f"bss_{name}"] = brier_skill_score(y, p[name])
        for name in ["chosen", "compact"]:
            t = paired_bootstrap_test(y, p[name], p["core"], METRICS["roc_auc"], n_boot=500)
            row.update({f"delta_{name}": t["diff"], f"ci_low_{name}": t["ci_low"], f"ci_high_{name}": t["ci_high"]})
        bt.append(row)
        logger.info(f"fold {T}: chosen {row['delta_chosen']:+.4f}, compact {row['delta_compact']:+.4f}")
    bt = pd.DataFrame(bt)
    clean = bt[bt["clean_fold"]]

    def line(name):
        return (f"- `{name}`: mean ROC-AUC {bt[f'auc_{name}'].mean():.4f} vs core {bt['auc_core'].mean():.4f} "
                f"(better in {(bt[f'delta_{name}'] > 0).sum()}/7 folds, clean folds {(clean[f'delta_{name}'] > 0).sum()}/3; "
                f"significant in {(bt[f'ci_low_{name}'] > 0).sum()}/7); mean BSS {bt[f'bss_{name}'].mean():.4f} "
                f"vs core {bt['bss_core'].mean():.4f}")

    save(bt, "feature_selection_backtest",
         f"Backtest: chosen `{chosen['config']}` and compact `{compact['config']}` vs core (27)",
         line("chosen") + "\n" + line("compact") + f"\n\nClean folds (after the validation period): {CLEAN_FOLDS}.\n\n"
         f"Chosen features ({len(sets['chosen'])}): {', '.join(f'`{c}`' for c in sets['chosen'])}")
    from src.features.production import SELECTED_FEATURES
    if set(sets["chosen"]) != set(SELECTED_FEATURES):
        logger.warning("Chosen set differs from SELECTED_FEATURES in src/features/production.py -- update it.")


if __name__ == "__main__":
    main()
