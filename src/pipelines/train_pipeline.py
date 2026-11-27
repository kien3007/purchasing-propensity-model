"""
End-to-End Training and Evaluation Pipeline.
Loads data, builds Point-in-Time feature matrices, trains the baseline ladder & LightGBM,
evaluates on OOT test cutoffs, and outputs performance reports.
"""
import sys
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from src.config.settings import MODELS_DIR, REPORTS_DIR, time_config
from src.data.loader import DataLoader
from src.features.time_windows import generate_point_in_time_labels
from src.features.feature_builder import PointInTimeFeatureExtractor
from src.features.production import FEATURE_VI, SELECTED_FEATURES, make_extractor
from src.models.baselines import (BaseRateBaseline, FrequencyRateBaseline, HeuristicRecencyBaseline,
                                  LogisticRegressionBaseline, PersistenceBaseline)
from src.models.trainer import LightGBMPropensityModel
from src.evaluation.metrics import compute_propensity_metrics
from src.evaluation.statistics import METRICS, bootstrap_ci, paired_bootstrap_test

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger("TrainPipeline")

# Report rows, strongest first, and the models LightGBM is tested against (paired bootstrap)
MODEL_LABELS = {
    "LightGBM": "LightGBM GBDT",
    "Logistic_Regression": "Logistic Regression (Linear)",
    "Frequency_Rate_60d": "Frequency-Rate Lookup (baskets_count_60d)",
    "Heuristic_Rule": "Heuristic On-Rhythm Rule",
    "Persistence_7d": "Persistence (shopped in the last 7 days)",
    "Base_Rate": "Base Rate (no skill)",
}
COMPARED = ["Logistic_Regression", "Frequency_Rate_60d", "Heuristic_Rule", "Persistence_7d"]
SHAP_SAMPLE_ROWS = 1000


def build_dataset_for_cutoffs(
    extractor: PointInTimeFeatureExtractor,
    baskets_df: pd.DataFrame,
    cutoffs: list,
    delta_t: int = time_config.prediction_window_days,
) -> Tuple[pd.DataFrame, pd.Series, List[str]]:
    """
    Extracts features and labels for multiple cutoff dates and stacks them.
    Guarantees strict Point-in-Time separation.
    """
    parts = []
    for t0 in cutoffs:
        logger.info(f"Extracting features and target labels for cutoff DAY = {t0}...")
        feats = extractor.extract_features_for_cutoff(t0)
        labels = generate_point_in_time_labels(baskets_df, cutoff_day=t0, delta_t=delta_t)
        parts.append(feats.merge(labels[["household_key", "cutoff_day", "target"]], on=["household_key", "cutoff_day"]))
    full_df = pd.concat(parts, ignore_index=True)
    feature_cols = [c for c in full_df.columns if c not in ("household_key", "cutoff_day", "target")]
    X, y = full_df[feature_cols], full_df["target"]
    logger.info(f"Built dataset: {len(X):,} rows, {len(feature_cols)} features. Positive target rate: {y.mean()*100:.2f}%")
    return X, y, feature_cols


def run_pipeline():
    logger.info("=== Starting Purchase Propensity Training Pipeline ===")
    splits = load_splits()
    feature_cols = list(SELECTED_FEATURES)
    logger.info(f"Model features: {len(feature_cols)} selected of {splits['train'][0].shape[1]} candidates")

    results, test_probs = train_baselines(splits, feature_cols)
    lgb_model = train_lightgbm(splits, feature_cols)
    test_probs["LightGBM"] = lgb_model.predict_proba(splits["test"][0])[:, 1]
    results["LightGBM"] = compute_propensity_metrics(splits["test"][1], test_probs["LightGBM"])
    m = results["LightGBM"]
    logger.info(f"[LightGBM]  PR-AUC: {m['pr_auc']:.4f} | ROC-AUC: {m['roc_auc']:.4f} | Brier: {m['brier_score']:.4f} | "
                f"ECE: {m['ece']:.4f} | Top Decile Lift: {m['top_decile_lift']:.2f}x")

    statistical_tests = add_uncertainty(results, test_probs, splits["test"][1].to_numpy())
    feat_imp, shap_ranking = explain_model(lgb_model, splits["test"][0], feature_cols)
    lgb_model.save(MODELS_DIR / "lightgbm_propensity_model.joblib")
    save_reports(results, statistical_tests, feat_imp, shap_ranking)
    logger.info("=== Purchase Propensity Training Pipeline Complete ===")
    return results


def load_splits() -> Dict[str, Tuple[pd.DataFrame, pd.Series]]:
    """Feature matrix (full candidate pool) and labels for the train / validation / OOT test cutoffs."""
    data = DataLoader.load_all()
    baskets = DataLoader.build_trip_level_baskets(trans_df=data["transactions"], product_df=data["products"])
    extractor = make_extractor(data, baskets)   # full pool; models use SELECTED_FEATURES (src/features/production.py)
    splits = {}
    for name, cutoffs in [("train", time_config.train_cutoffs), ("val", time_config.val_cutoffs),
                          ("test", time_config.test_cutoffs)]:
        logger.info(f"Building {name} set across cutoffs: {cutoffs}")
        X, y, _ = build_dataset_for_cutoffs(extractor, baskets, cutoffs)
        splits[name] = (X, y)
    return splits


def train_baselines(splits, feature_cols) -> Tuple[Dict, Dict]:
    """Baseline ladder (simplest first). Rules read one column of the full matrix each; Logistic Regression
    uses the same selected features as LightGBM. Returns test metrics and test probabilities."""
    (X_train, y_train), (X_test, y_test) = splits["train"], splits["test"]
    baselines = [
        ("Base_Rate", BaseRateBaseline(), None),
        ("Persistence_7d", PersistenceBaseline(), None),
        ("Heuristic_Rule", HeuristicRecencyBaseline(), None),
        ("Frequency_Rate_60d", FrequencyRateBaseline(), None),
        ("Logistic_Regression", LogisticRegressionBaseline(), feature_cols),
    ]
    results, test_probs = {}, {}
    for name, model, cols in baselines:
        Xa, Xb = (X_train, X_test) if cols is None else (X_train[cols], X_test[cols])
        test_probs[name] = model.fit(Xa, y_train).predict_proba(Xb)[:, 1]
        results[name] = m = compute_propensity_metrics(y_test, test_probs[name])
        logger.info(f"[{name:<20}] ROC-AUC {m['roc_auc']:.4f} | BSS {m['brier_skill_score']:.3f} | "
                    f"Brier {m['brier_score']:.4f} | Top Decile Lift {m['top_decile_lift']:.2f}x")
    return results, test_probs


def train_lightgbm(splits, feature_cols) -> LightGBMPropensityModel:
    """LightGBM on the selected features, early stopping on the validation cutoffs."""
    (X_train, y_train), (X_val, y_val) = splits["train"], splits["val"]
    categorical_cols = [c for c in feature_cols
                        if X_train[c].dtype.name == "category" or str(X_train[c].dtype) == "object"]
    logger.info(f"Identified {len(categorical_cols)} categorical features: {categorical_cols}")
    logger.info("Training Main Model: LightGBM GBDT...")
    return LightGBMPropensityModel().fit(X_train=X_train[feature_cols], y_train=y_train, X_val=X_val[feature_cols],
                                         y_val=y_val, categorical_features=categorical_cols)


def add_uncertainty(results, test_probs, y_test) -> Dict:
    """Bootstrap CIs for every model (stored in `results`) and paired tests of LightGBM vs each alternative."""
    logger.info("Computing bootstrap confidence intervals and paired model comparisons...")
    for name, prob in test_probs.items():
        for metric_name, fn in METRICS.items():
            ci = bootstrap_ci(y_test, prob, fn)
            results[name][f"{metric_name}_ci"] = [ci["ci_low"], ci["ci_high"]]
    tests = {f"LightGBM_vs_{other}__{metric_name}": paired_bootstrap_test(y_test, test_probs["LightGBM"],
                                                                          test_probs[other], fn)
             for other in COMPARED for metric_name, fn in METRICS.items()}
    for key, t in tests.items():
        logger.info(f"  {key:<50}: diff {t['diff']:+.4f}  95% CI [{t['ci_low']:+.4f}, {t['ci_high']:+.4f}]  p = {t['p_value']:.3f}")
    return tests


def explain_model(lgb_model, X_test, feature_cols, n_shap=SHAP_SAMPLE_ROWS) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Tree-gain ranking and mean |SHAP| ranking (on the first `n_shap` test rows)."""
    feat_imp = lgb_model.get_feature_importances(importance_type="gain")
    logger.info("Xếp hạng feature (Tree Gain):")
    for idx, row in feat_imp.head(10).iterrows():
        logger.info(f"  {idx+1:2d}. {row['feature']:<32} : {row['importance_gain']:>12,.1f}")
    logger.info("Computing SHAP explanations on test sample...")
    shap_vals, _ = lgb_model.explain(X_test.iloc[:min(n_shap, len(X_test))])
    shap_ranking = (pd.DataFrame({"feature": feature_cols, "mean_abs_shap": np.mean(np.abs(shap_vals), axis=0)})
                    .sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True))
    logger.info("Xếp hạng ảnh hưởng (mean |SHAP|):")
    for idx, row in shap_ranking.head(10).iterrows():
        logger.info(f"  {idx+1:2d}. {row['feature']:<32} : {row['mean_abs_shap']:>8.4f}")
    return feat_imp, shap_ranking


def save_reports(results, statistical_tests, feat_imp, shap_ranking) -> None:
    serializable = {name: {k: (v.to_dict(orient="records") if isinstance(v, pd.DataFrame) else v) for k, v in m.items()}
                    for name, m in results.items()}
    serializable["statistical_tests"] = statistical_tests
    json_path = REPORTS_DIR / "model_performance_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)
    logger.info(f"Saved evaluation metrics JSON to {json_path}")
    md_path = REPORTS_DIR / "model_performance_summary.md"
    generate_markdown_report(results, feat_imp, shap_ranking, md_path, statistical_tests)
    logger.info(f"Saved evaluation Markdown report to {md_path}")


# ----- Markdown report -----

def generate_markdown_report(results, feat_imp, shap_ranking, filepath: Path, statistical_tests: Optional[Dict] = None):
    """Generate executive and technical evaluation report in Markdown."""
    md = (_md_benchmark(results) + _md_uncertainty(results) + _md_paired_tests(statistical_tests)
          + _md_deciles(results["LightGBM"]) + _md_gain(feat_imp) + _md_shap(shap_ranking))
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(md)


def _md_benchmark(results) -> str:
    lgbm = results["LightGBM"]

    def fmt_row(name, m, bold=False):
        cells = [f"{m['roc_auc']:.4f}", f"{m['brier_skill_score']:.3f}", f"{m['brier_score']:.4f}",
                 f"{m['log_loss']:.3f}", f"{m['ece']:.4f}", f"{m['pr_auc']:.4f}",
                 f"{m['top_decile_lift']:.2f}x", f"{m['top_2_deciles_gains_pct']:.1f}%"]
        if bold:
            name, cells = f"**{name}**", [f"**{c}**" for c in cells]
        return f"| {name} | " + " | ".join(cells) + " |"

    rows = chr(10).join(fmt_row(label, results[k], bold=(k == "LightGBM")) for k, label in MODEL_LABELS.items())
    return f"""# Purchase Propensity Model - Performance & Benchmark Report

## 1. Executive Summary & Benchmark Comparison (Out-of-Time Test Set)

| Model Architecture | ROC-AUC | Brier Skill Score | Brier Score | Log Loss | ECE | PR-AUC | Top Decile Lift | Top 20% Cumulative Gains |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{rows}

*Base rate on Out-Of-Time Test set: {lgbm['base_rate']*100:.2f}%. With a base rate this high, a random
ranker already scores PR-AUC ~ base rate and the maximum achievable top-decile lift is
{1/lgbm['base_rate']:.2f}x, so ROC-AUC and Brier Skill Score are the primary metrics.*
"""


def _md_uncertainty(results) -> str:
    md = """
### 1b. Uncertainty (1,000 bootstrap resamples of the OOT test set)

| Model | ROC-AUC [95% CI] | Brier Skill Score [95% CI] |
| :--- | :---: | :---: |
"""
    for k, label in MODEL_LABELS.items():
        m = results[k]
        if "roc_auc_ci" in m:
            md += (f"| {label} | {m['roc_auc']:.4f} [{m['roc_auc_ci'][0]:.4f}, {m['roc_auc_ci'][1]:.4f}] | "
                   f"{m['brier_skill_score']:.3f} [{m['brier_skill_score_ci'][0]:.3f}, {m['brier_skill_score_ci'][1]:.3f}] |\n")
    return md


def _md_paired_tests(statistical_tests) -> str:
    if not statistical_tests:
        return ""
    md = """
**Paired bootstrap comparison** (both models scored on the same resampled rows):

| Comparison | Metric | Difference | 95% CI | p-value |
| :--- | :--- | :---: | :---: | :---: |
"""
    for key, t in statistical_tests.items():
        pair, metric = key.split("__")
        md += (f"| {pair.replace('_vs_', ' − ')} | {metric} | {t['diff']:+.4f} | "
               f"[{t['ci_low']:+.4f}, {t['ci_high']:+.4f}] | {t['p_value']:.3f} |\n")
    return md


def _md_deciles(lgbm) -> str:
    md = """
---

## 2. Decile Lift Table (LightGBM)

| Decile | Households | Actual Buyers | Predicted Prob | Actual Conversion | Lift vs Base Rate | Cumulative Gains (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for _, row in lgbm["decile_table"].iterrows():
        md += (f"| {row['decile']} | {int(row['households']):,} | {int(row['actual_buyers']):,} | "
               f"{row['avg_predicted_prob']*100:.1f}% | {row['actual_response_rate']*100:.1f}% | "
               f"{row['lift']:.2f}x | {row['cum_gains_pct']:.1f}% |\n")
    return md


def _md_gain(feat_imp) -> str:
    md = """
---

## 3. Xếp hạng feature (Tree Gain, 10 hạng đầu)

| Rank | Feature Name | Total Gain Importance | Business Interpretation |
| :---: | :--- | :---: | :--- |
"""
    for idx, row in feat_imp.head(10).iterrows():
        label = FEATURE_VI.get(row["feature"], "Chỉ số hành vi / nhân khẩu học")
        md += f"| {idx+1} | `{row['feature']}` | {row['importance_gain']:,.1f} | {label} |\n"
    return md


def _md_shap(shap_ranking) -> str:
    md = """
---

## 4. Xếp hạng ảnh hưởng (Mean |SHAP|, 10 hạng đầu)

| Hạng | Feature | Mức ảnh hưởng (mean |SHAP|, log-odds) |
| :---: | :--- | :---: |
"""
    for idx, row in shap_ranking.head(10).iterrows():
        md += f"| {idx+1} | `{row['feature']}` | {row['mean_abs_shap']:.4f} |\n"
    return md


if __name__ == "__main__":
    run_pipeline()
