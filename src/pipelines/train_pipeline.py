"""
End-to-End Training and Evaluation Pipeline.
Loads data, builds Point-in-Time feature matrices, trains the baseline ladder & LightGBM,
evaluates on OOT test cutoffs, and outputs performance reports.
"""
import sys
import json
import logging
from pathlib import Path
from typing import Tuple, List, Dict, Any, Optional
import numpy as np
import pandas as pd

from src.config.settings import time_config, model_config, MODELS_DIR, REPORTS_DIR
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
    feature_dfs = []
    label_dfs = []

    for t0 in cutoffs:
        logger.info(f"Extracting features and target labels for cutoff DAY = {t0}...")
        f_df = extractor.extract_features_for_cutoff(t0)
        l_df = generate_point_in_time_labels(baskets_df, cutoff_day=t0, delta_t=delta_t)
        
        merged = f_df.merge(l_df[["household_key", "cutoff_day", "target"]], on=["household_key", "cutoff_day"])
        feature_dfs.append(merged)

    full_df = pd.concat(feature_dfs, ignore_index=True)
    
    # Exclude metadata columns from feature matrix
    exclude_cols = ["household_key", "cutoff_day", "target"]
    feature_cols = [c for c in full_df.columns if c not in exclude_cols]
    
    X = full_df[feature_cols]
    y = full_df["target"]
    
    logger.info(f"Built dataset: {len(X):,} rows, {len(feature_cols)} features. Positive target rate: {y.mean()*100:.2f}%")
    return X, y, feature_cols


def run_pipeline():
    logger.info("=== Starting Purchase Propensity Training Pipeline ===")

    # 1. Load Cleaned Data
    data = DataLoader.load_all()
    baskets = DataLoader.build_trip_level_baskets(
        trans_df=data["transactions"],
        product_df=data["products"],
    )

    # 2. Feature extractor for the full candidate pool; models use SELECTED_FEATURES
    #    (chosen by src/experiments/feature_selection.py, see src/features/production.py)
    extractor = make_extractor(data, baskets)

    # 3. Build Datasets
    logger.info(f"Building Training set across cutoffs: {time_config.train_cutoffs}")
    X_train, y_train, _ = build_dataset_for_cutoffs(
        extractor, baskets, time_config.train_cutoffs, delta_t=time_config.prediction_window_days
    )
    feature_cols = list(SELECTED_FEATURES)
    logger.info(f"Model features: {len(feature_cols)} selected of {X_train.shape[1]} candidates")

    logger.info(f"Building Validation set across cutoffs: {time_config.val_cutoffs}")
    X_val, y_val, _ = build_dataset_for_cutoffs(
        extractor, baskets, time_config.val_cutoffs, delta_t=time_config.prediction_window_days
    )

    logger.info(f"Building Out-Of-Time (OOT) Test set across cutoffs: {time_config.test_cutoffs}")
    X_test, y_test, _ = build_dataset_for_cutoffs(
        extractor, baskets, time_config.test_cutoffs, delta_t=time_config.prediction_window_days
    )

    # Identify categorical columns
    categorical_cols = [
        col for col in feature_cols
        if X_train[col].dtype.name == "category" or str(X_train[col].dtype) == "object"
    ]
    logger.info(f"Identified {len(categorical_cols)} categorical features: {categorical_cols}")

    results = {}

    # 4. Baseline ladder (simplest first). Rules use the full candidate matrix (they read one column each);
    #    Logistic Regression uses the same selected features as LightGBM.
    baselines = [
        ("Base_Rate", BaseRateBaseline(), None),
        ("Persistence_7d", PersistenceBaseline(), None),
        ("Heuristic_Rule", HeuristicRecencyBaseline(), None),
        ("Frequency_Rate_60d", FrequencyRateBaseline(), None),
        ("Logistic_Regression", LogisticRegressionBaseline(), feature_cols),
    ]
    test_probs = {}
    for name, model, cols in baselines:
        Xa, Xb = (X_train, X_test) if cols is None else (X_train[cols], X_test[cols])
        test_probs[name] = model.fit(Xa, y_train).predict_proba(Xb)[:, 1]
        results[name] = compute_propensity_metrics(y_test, test_probs[name])
        m = results[name]
        logger.info(f"[{name:<20}] ROC-AUC {m['roc_auc']:.4f} | BSS {m['brier_skill_score']:.3f} | "
                    f"Brier {m['brier_score']:.4f} | Top Decile Lift {m['top_decile_lift']:.2f}x")

    # 6. Main Model: LightGBM GBDT
    logger.info("Training Main Model: LightGBM GBDT...")
    lgb_model = LightGBMPropensityModel()
    lgb_model.fit(
        X_train=X_train[feature_cols],
        y_train=y_train,
        X_val=X_val[feature_cols],
        y_val=y_val,
        categorical_features=categorical_cols,
    )
    y_prob_lgb = lgb_model.predict_proba(X_test)[:, 1]
    results["LightGBM"] = compute_propensity_metrics(y_test, y_prob_lgb)
    logger.info(
        f"[LightGBM]  PR-AUC: {results['LightGBM']['pr_auc']:.4f} | "
        f"ROC-AUC: {results['LightGBM']['roc_auc']:.4f} | "
        f"Brier: {results['LightGBM']['brier_score']:.4f} | "
        f"ECE: {results['LightGBM']['ece']:.4f} | "
        f"Top Decile Lift: {results['LightGBM']['top_decile_lift']:.2f}x"
    )

    # 6b. Statistical uncertainty on the OOT test set
    logger.info("Computing bootstrap confidence intervals and paired model comparisons...")
    test_probs["LightGBM"] = y_prob_lgb
    y_test_arr = y_test.to_numpy()
    for name, prob in test_probs.items():
        for metric_name, fn in METRICS.items():
            ci = bootstrap_ci(y_test_arr, prob, fn)
            results[name][f"{metric_name}_ci"] = [ci["ci_low"], ci["ci_high"]]
    statistical_tests = {}
    for a, b in [("LightGBM", other) for other in COMPARED]:
        for metric_name, fn in METRICS.items():
            statistical_tests[f"{a}_vs_{b}__{metric_name}"] = paired_bootstrap_test(
                y_test_arr, test_probs[a], test_probs[b], fn
            )
    for key, t in statistical_tests.items():
        logger.info(
            f"  {key:<50}: diff {t['diff']:+.4f}  95% CI [{t['ci_low']:+.4f}, {t['ci_high']:+.4f}]  p = {t['p_value']:.3f}"
        )

    # 7. Feature Importance & SHAP Drivers
    feat_imp = lgb_model.get_feature_importances(importance_type="gain")
    logger.info("Xếp hạng feature (Tree Gain):")
    for idx, row in feat_imp.head(10).iterrows():
        logger.info(f"  {idx+1:2d}. {row['feature']:<32} : {row['importance_gain']:>12,.1f}")

    # SHAP summary on a sample of test data
    logger.info("Computing SHAP explanations on test sample...")
    sample_size = min(1000, len(X_test))
    X_sample = X_test.iloc[:sample_size]
    shap_vals, _ = lgb_model.explain(X_sample)
    mean_abs_shap = np.mean(np.abs(shap_vals), axis=0)
    shap_ranking = pd.DataFrame({
        "feature": feature_cols,
        "mean_abs_shap": mean_abs_shap,
    }).sort_values(by="mean_abs_shap", ascending=False).reset_index(drop=True)
    
    logger.info("Xếp hạng ảnh hưởng (mean |SHAP|):")
    for idx, row in shap_ranking.head(10).iterrows():
        logger.info(f"  {idx+1:2d}. {row['feature']:<32} : {row['mean_abs_shap']:>8.4f}")

    # 8. Save Model Pipeline
    model_save_path = MODELS_DIR / "lightgbm_propensity_model.joblib"
    lgb_model.save(model_save_path)

    # 9. Save Evaluation Report
    # Clean decile table for JSON export
    serializable_results = {}
    for model_name, m in results.items():
        serializable_results[model_name] = {
            k: (v.to_dict(orient="records") if isinstance(v, pd.DataFrame) else v)
            for k, v in m.items()
        }
    serializable_results["statistical_tests"] = statistical_tests

    report_json_path = REPORTS_DIR / "model_performance_summary.json"
    with open(report_json_path, "w", encoding="utf-8") as f:
        json.dump(serializable_results, f, indent=2)
    logger.info(f"Saved evaluation metrics JSON to {report_json_path}")

    # Save Markdown summary report
    markdown_report_path = REPORTS_DIR / "model_performance_summary.md"
    generate_markdown_report(results, feat_imp, shap_ranking, markdown_report_path, statistical_tests)
    logger.info(f"Saved evaluation Markdown report to {markdown_report_path}")

    logger.info("=== Purchase Propensity Training Pipeline Complete ===")
    return results


def generate_markdown_report(results, feat_imp, shap_ranking, filepath: Path, statistical_tests: Optional[Dict] = None):
    """Generate executive and technical evaluation report in Markdown."""
    lgbm = results["LightGBM"]

    def fmt_row(name, m, bold=False):
        cells = [
            f"{m['roc_auc']:.4f}", f"{m['brier_skill_score']:.3f}", f"{m['brier_score']:.4f}",
            f"{m['log_loss']:.3f}", f"{m['ece']:.4f}", f"{m['pr_auc']:.4f}",
            f"{m['top_decile_lift']:.2f}x", f"{m['top_2_deciles_gains_pct']:.1f}%",
        ]
        if bold:
            name, cells = f"**{name}**", [f"**{c}**" for c in cells]
        return f"| {name} | " + " | ".join(cells) + " |"

    md = f"""# Purchase Propensity Model - Performance & Benchmark Report

## 1. Executive Summary & Benchmark Comparison (Out-of-Time Test Set)

| Model Architecture | ROC-AUC | Brier Skill Score | Brier Score | Log Loss | ECE | PR-AUC | Top Decile Lift | Top 20% Cumulative Gains |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
{chr(10).join(fmt_row(label, results[k], bold=(k == "LightGBM")) for k, label in MODEL_LABELS.items())}

*Base rate on Out-Of-Time Test set: {lgbm['base_rate']*100:.2f}%. With a base rate this high, a random
ranker already scores PR-AUC ~ base rate and the maximum achievable top-decile lift is
{1/lgbm['base_rate']:.2f}x, so ROC-AUC and Brier Skill Score are the primary metrics.*

### 1b. Uncertainty (1,000 bootstrap resamples of the OOT test set)

| Model | ROC-AUC [95% CI] | Brier Skill Score [95% CI] |
| :--- | :---: | :---: |
"""
    for k, label in MODEL_LABELS.items():
        m = results[k]
        if "roc_auc_ci" in m:
            md += (
                f"| {label} | {m['roc_auc']:.4f} [{m['roc_auc_ci'][0]:.4f}, {m['roc_auc_ci'][1]:.4f}] | "
                f"{m['brier_skill_score']:.3f} [{m['brier_skill_score_ci'][0]:.3f}, {m['brier_skill_score_ci'][1]:.3f}] |\n"
            )
    if statistical_tests:
        md += """
**Paired bootstrap comparison** (both models scored on the same resampled rows):

| Comparison | Metric | Difference | 95% CI | p-value |
| :--- | :--- | :---: | :---: | :---: |
"""
        for key, t in statistical_tests.items():
            pair, metric = key.split("__")
            md += (
                f"| {pair.replace('_vs_', ' − ')} | {metric} | {t['diff']:+.4f} | "
                f"[{t['ci_low']:+.4f}, {t['ci_high']:+.4f}] | {t['p_value']:.3f} |\n"
            )
    md += f"""
---

## 2. Decile Lift Table (LightGBM)

| Decile | Households | Actual Buyers | Predicted Prob | Actual Conversion | Lift vs Base Rate | Cumulative Gains (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
"""
    for _, row in lgbm["decile_table"].iterrows():
        md += f"| {row['decile']} | {int(row['households']):,} | {int(row['actual_buyers']):,} | {row['avg_predicted_prob']*100:.1f}% | {row['actual_response_rate']*100:.1f}% | {row['lift']:.2f}x | {row['cum_gains_pct']:.1f}% |\n"

    md += """
---

## 3. Xếp hạng feature (Tree Gain, 10 hạng đầu)

| Rank | Feature Name | Total Gain Importance | Business Interpretation |
| :---: | :--- | :---: | :--- |
"""
    interpretations = FEATURE_VI

    for idx, row in feat_imp.head(10).iterrows():
        feat = row["feature"]
        interp = interpretations.get(feat, "Chỉ số hành vi / nhân khẩu học")
        md += f"| {idx+1} | `{feat}` | {row['importance_gain']:,.1f} | {interp} |\n"

    md += """
---

## 4. Xếp hạng ảnh hưởng (Mean |SHAP|, 10 hạng đầu)

| Hạng | Feature | Mức ảnh hưởng (mean |SHAP|, log-odds) |
| :---: | :--- | :---: |
"""
    for idx, row in shap_ranking.head(10).iterrows():
        md += f"| {idx+1} | `{row['feature']}` | {row['mean_abs_shap']:.4f} |\n"

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(md)


if __name__ == "__main__":
    run_pipeline()
