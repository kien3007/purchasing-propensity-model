# Purchase Propensity Model - Performance & Benchmark Report

## 1. Executive Summary & Benchmark Comparison (Out-of-Time Test Set)

| Model Architecture | ROC-AUC | Brier Skill Score | Brier Score | Log Loss | ECE | PR-AUC | Top Decile Lift | Top 20% Cumulative Gains |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM GBDT** | **0.8657** | **0.366** | **0.1361** | **0.416** | **0.0117** | **0.9354** | **1.45x** | **28.7%** |
| Logistic Regression (Linear) | 0.8642 | 0.361 | 0.1371 | 0.420 | 0.0174 | 0.9343 | 1.45x | 28.6% |
| Heuristic On-Rhythm Rule | 0.6982 | -0.214 | 0.2605 | 1.018 | 0.1965 | 0.8165 | 1.31x | 24.6% |

*Base rate on Out-Of-Time Test set: 68.83%. With a base rate this high, a random
ranker already scores PR-AUC ~ base rate and the maximum achievable top-decile lift is
1.45x, so ROC-AUC and Brier Skill Score are the primary metrics.*

### 1b. Uncertainty (1,000 bootstrap resamples of the OOT test set)

| Model | ROC-AUC [95% CI] | Brier Skill Score [95% CI] |
| :--- | :---: | :---: |
| LightGBM GBDT | 0.8657 [0.8602, 0.8710] | 0.366 [0.352, 0.378] |
| Logistic Regression (Linear) | 0.8642 [0.8586, 0.8694] | 0.361 [0.347, 0.374] |
| Heuristic On-Rhythm Rule | 0.6982 [0.6895, 0.7073] | -0.214 [-0.243, -0.188] |

**Paired bootstrap comparison** (both models scored on the same resampled rows):

| Comparison | Metric | Difference | 95% CI | p-value |
| :--- | :--- | :---: | :---: | :---: |
| LightGBM − Logistic_Regression | roc_auc | +0.0015 | [+0.0005, +0.0025] | 0.000 |
| LightGBM − Logistic_Regression | brier_skill_score | +0.0046 | [+0.0022, +0.0070] | 0.000 |
| LightGBM − Heuristic_Rule | roc_auc | +0.1675 | [+0.1596, +0.1757] | 0.000 |
| LightGBM − Heuristic_Rule | brier_skill_score | +0.5799 | [+0.5553, +0.6060] | 0.000 |

---

## 2. Decile Lift Table (LightGBM)

| Decile | Households | Actual Buyers | Predicted Prob | Actual Conversion | Lift vs Base Rate | Cumulative Gains (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decile 1 | 1,750 | 1,742 | 99.3% | 99.5% | 1.45x | 14.5% |
| Decile 2 | 1,750 | 1,715 | 97.9% | 98.0% | 1.42x | 28.7% |
| Decile 3 | 1,750 | 1,661 | 95.0% | 94.9% | 1.38x | 42.5% |
| Decile 4 | 1,750 | 1,563 | 90.2% | 89.3% | 1.30x | 55.5% |
| Decile 5 | 1,750 | 1,422 | 82.7% | 81.3% | 1.18x | 67.3% |
| Decile 6 | 1,750 | 1,235 | 72.4% | 70.6% | 1.03x | 77.5% |
| Decile 7 | 1,750 | 1,043 | 60.7% | 59.6% | 0.87x | 86.2% |
| Decile 8 | 1,750 | 851 | 49.3% | 48.6% | 0.71x | 93.2% |
| Decile 9 | 1,750 | 532 | 35.0% | 30.4% | 0.44x | 97.7% |
| Decile 10 | 1,750 | 282 | 15.9% | 16.1% | 0.23x | 100.0% |

---

## 3. Top 10 Feature Importance (Tree Split Gain)

| Rank | Feature Name | Total Gain Importance | Business Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `active_weeks_12w` | 115,669.5 | Tỷ lệ tuần có đi chợ (12 tuần) |
| 2 | `baskets_count_60d` | 37,988.4 | Số chuyến 60 ngày |
| 3 | `personal_return_prob_14d` | 30,457.9 | Xác suất quay lại cá nhân |
| 4 | `shopping_days_28d` | 23,202.8 | Số ngày đi chợ (28 ngày) |
| 5 | `days_since_last_basket` | 11,028.7 | Số ngày từ chuyến gần nhất |
| 6 | `hist_14d_hit_rate_8w` | 9,362.2 | Tỷ lệ trúng 14 ngày (8 tuần) |
| 7 | `baskets_count_30d` | 7,221.9 | Số chuyến 30 ngày |
| 8 | `baskets_count_90d` | 6,876.0 | Số chuyến 90 ngày |
| 9 | `hist_14d_hit_rate_24w` | 5,761.7 | Tỷ lệ trúng 14 ngày (24 tuần) |
| 10 | `max_gap_90d` | 4,575.8 | Khoảng nghỉ dài nhất (90 ngày) |

---

## 4. Top 10 SHAP Explanations (Mean Absolute SHAP Value)

| Rank | Feature | Mean |SHAP| (Log-odds Impact) |
| :---: | :--- | :---: |
| 1 | `active_weeks_12w` | 0.3855 |
| 2 | `shopping_days_28d` | 0.2993 |
| 3 | `personal_return_prob_14d` | 0.2687 |
| 4 | `baskets_count_60d` | 0.1676 |
| 5 | `classification_3` | 0.1389 |
| 6 | `max_gap_90d` | 0.1179 |
| 7 | `baskets_count_30d` | 0.0709 |
| 8 | `hist_14d_hit_rate_24w` | 0.0683 |
| 9 | `days_since_last_basket` | 0.0677 |
| 10 | `hist_14d_hit_rate_8w` | 0.0644 |
