# Purchase Propensity Model - Performance & Benchmark Report

## 1. Executive Summary & Benchmark Comparison (Out-of-Time Test Set)

| Model Architecture | ROC-AUC | Brier Skill Score | Brier Score | Log Loss | ECE | PR-AUC | Top Decile Lift | Top 20% Cumulative Gains |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM GBDT** | **0.8600** | **0.349** | **0.1363** | **0.419** | **0.0241** | **0.9350** | **1.42x** | **28.0%** |
| Logistic Regression (Linear) | 0.8543 | 0.336 | 0.1391 | 0.428 | 0.0223 | 0.9317 | 1.42x | 27.9% |
| Heuristic On-Rhythm Rule | 0.6059 | -0.400 | 0.2932 | 1.120 | 0.2094 | 0.7808 | 1.30x | 22.2% |

*Base rate on Out-Of-Time Test set: 70.14%. With a base rate this high, a random
ranker already scores PR-AUC ~ base rate and the maximum achievable top-decile lift is
1.43x, so ROC-AUC and Brier Skill Score are the primary metrics.*

### 1b. Uncertainty (1,000 bootstrap resamples of the OOT test set)

| Model | ROC-AUC [95% CI] | Brier Skill Score [95% CI] |
| :--- | :---: | :---: |
| LightGBM GBDT | 0.8600 [0.8501, 0.8710] | 0.349 [0.325, 0.373] |
| Logistic Regression (Linear) | 0.8543 [0.8442, 0.8654] | 0.336 [0.311, 0.362] |
| Heuristic On-Rhythm Rule | 0.6059 [0.5873, 0.6232] | -0.400 [-0.455, -0.352] |

**Paired bootstrap comparison** (both models scored on the same resampled rows):

| Comparison | Metric | Difference | 95% CI | p-value |
| :--- | :--- | :---: | :---: | :---: |
| LightGBM − Logistic_Regression | roc_auc | +0.0057 | [+0.0030, +0.0083] | 0.000 |
| LightGBM − Logistic_Regression | brier_skill_score | +0.0134 | [+0.0067, +0.0194] | 0.000 |
| LightGBM − Heuristic_Rule | roc_auc | +0.2541 | [+0.2366, +0.2744] | 0.000 |
| LightGBM − Heuristic_Rule | brier_skill_score | +0.7492 | [+0.6957, +0.8013] | 0.000 |

---

## 2. Decile Lift Table (LightGBM)

| Decile | Households | Actual Buyers | Predicted Prob | Actual Conversion | Lift vs Base Rate | Cumulative Gains (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decile 1 | 500 | 497 | 98.0% | 99.4% | 1.42x | 14.2% |
| Decile 2 | 500 | 484 | 96.5% | 96.8% | 1.38x | 28.0% |
| Decile 3 | 500 | 480 | 93.5% | 96.0% | 1.37x | 41.7% |
| Decile 4 | 500 | 451 | 88.6% | 90.2% | 1.29x | 54.5% |
| Decile 5 | 500 | 417 | 81.2% | 83.4% | 1.19x | 66.4% |
| Decile 6 | 500 | 351 | 70.8% | 70.2% | 1.00x | 76.4% |
| Decile 7 | 500 | 313 | 58.4% | 62.6% | 0.89x | 85.3% |
| Decile 8 | 500 | 255 | 47.6% | 51.0% | 0.73x | 92.6% |
| Decile 9 | 500 | 173 | 33.8% | 34.6% | 0.49x | 97.5% |
| Decile 10 | 500 | 86 | 17.0% | 17.2% | 0.25x | 100.0% |

---

## 3. Top 10 Feature Importance (Tree Split Gain)

| Rank | Feature Name | Total Gain Importance | Business Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `baskets_count_60d` | 72,793.4 | Chỉ số hành vi / nhân khẩu học |
| 2 | `baskets_count_90d` | 41,441.6 | Chỉ số hành vi / nhân khẩu học |
| 3 | `baskets_count_30d` | 13,994.3 | Tần suất mua sắm 30 ngày gần nhất |
| 4 | `days_since_last_basket` | 11,439.6 | Số ngày trôi qua kể từ giỏ hàng gần nhất |
| 5 | `std_inter_trip` | 5,962.0 | Chỉ số hành vi / nhân khẩu học |
| 6 | `baskets_count_180d` | 5,428.5 | Chỉ số hành vi / nhân khẩu học |
| 7 | `spend_30d` | 3,505.6 | Tổng chi tiêu 30 ngày gần nhất |
| 8 | `urgency_ratio` | 2,840.5 | Tỷ lệ quá hạn chu kỳ cá nhân (Recency / Chu kỳ trung vị) |
| 9 | `frequency_momentum_30_vs_90` | 2,301.2 | Gia tốc tần suất (30 ngày gần đây tăng hay chậm) |
| 10 | `days_since_last_perishable` | 2,299.8 | Số ngày kể từ lần mua thực phẩm tươi sống cuối |

---

## 4. Top 10 SHAP Explanations (Mean Absolute SHAP Value)

| Rank | Feature | Mean |SHAP| (Log-odds Impact) |
| :---: | :--- | :---: |
| 1 | `baskets_count_60d` | 0.5074 |
| 2 | `baskets_count_90d` | 0.3116 |
| 3 | `baskets_count_30d` | 0.1944 |
| 4 | `days_since_last_basket` | 0.1757 |
| 5 | `std_inter_trip` | 0.1350 |
| 6 | `spend_30d` | 0.1039 |
| 7 | `baskets_count_180d` | 0.0938 |
| 8 | `classification_3` | 0.0512 |
| 9 | `days_since_last_perishable` | 0.0503 |
| 10 | `frequency_momentum_30_vs_90` | 0.0494 |
