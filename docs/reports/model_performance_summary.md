# Purchase Propensity Model - Performance & Benchmark Report

## 1. Executive Summary & Benchmark Comparison (Out-of-Time Test Set)

| Model Architecture | ROC-AUC | Brier Skill Score | Brier Score | Log Loss | ECE | PR-AUC | Top Decile Lift | Top 20% Cumulative Gains |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM GBDT** | **0.8607** | **0.351** | **0.1360** | **0.417** | **0.0208** | **0.9352** | **1.41x** | **28.1%** |
| Logistic Regression (Linear) | 0.8545 | 0.336 | 0.1391 | 0.428 | 0.0225 | 0.9318 | 1.42x | 27.9% |
| Heuristic On-Rhythm Rule | 0.6441 | -0.249 | 0.2616 | 0.960 | 0.1965 | 0.7931 | 1.30x | 22.3% |

*Base rate on Out-Of-Time Test set: 70.14%. With a base rate this high, a random
ranker already scores PR-AUC ~ base rate and the maximum achievable top-decile lift is
1.43x, so ROC-AUC and Brier Skill Score are the primary metrics.*

### 1b. Uncertainty (1,000 bootstrap resamples of the OOT test set)

| Model | ROC-AUC [95% CI] | Brier Skill Score [95% CI] |
| :--- | :---: | :---: |
| LightGBM GBDT | 0.8607 [0.8508, 0.8714] | 0.351 [0.326, 0.376] |
| Logistic Regression (Linear) | 0.8545 [0.8441, 0.8654] | 0.336 [0.311, 0.362] |
| Heuristic On-Rhythm Rule | 0.6441 [0.6254, 0.6617] | -0.249 [-0.298, -0.203] |

**Paired bootstrap comparison** (both models scored on the same resampled rows):

| Comparison | Metric | Difference | 95% CI | p-value |
| :--- | :--- | :---: | :---: | :---: |
| LightGBM − Logistic_Regression | roc_auc | +0.0062 | [+0.0038, +0.0088] | 0.000 |
| LightGBM − Logistic_Regression | brier_skill_score | +0.0145 | [+0.0086, +0.0204] | 0.000 |
| LightGBM − Heuristic_Rule | roc_auc | +0.2167 | [+0.1993, +0.2363] | 0.000 |
| LightGBM − Heuristic_Rule | brier_skill_score | +0.5994 | [+0.5516, +0.6465] | 0.000 |

---

## 2. Decile Lift Table (LightGBM)

| Decile | Households | Actual Buyers | Predicted Prob | Actual Conversion | Lift vs Base Rate | Cumulative Gains (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decile 1 | 500 | 495 | 99.3% | 99.0% | 1.41x | 14.1% |
| Decile 2 | 500 | 490 | 97.6% | 98.0% | 1.40x | 28.1% |
| Decile 3 | 500 | 472 | 94.4% | 94.4% | 1.35x | 41.5% |
| Decile 4 | 500 | 456 | 89.4% | 91.2% | 1.30x | 54.5% |
| Decile 5 | 500 | 423 | 82.0% | 84.6% | 1.21x | 66.6% |
| Decile 6 | 500 | 343 | 70.9% | 68.6% | 0.98x | 76.4% |
| Decile 7 | 500 | 317 | 58.3% | 63.4% | 0.90x | 85.4% |
| Decile 8 | 500 | 252 | 46.7% | 50.4% | 0.72x | 92.6% |
| Decile 9 | 500 | 172 | 32.2% | 34.4% | 0.49x | 97.5% |
| Decile 10 | 500 | 87 | 15.1% | 17.4% | 0.25x | 100.0% |

---

## 3. Top 10 Feature Importance (Tree Split Gain)

| Rank | Feature Name | Total Gain Importance | Business Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `baskets_count_60d` | 50,010.1 | Chỉ số hành vi / nhân khẩu học |
| 2 | `baskets_count_90d` | 38,134.4 | Chỉ số hành vi / nhân khẩu học |
| 3 | `baskets_count_30d` | 12,170.3 | Tần suất mua sắm 30 ngày gần nhất |
| 4 | `baskets_count_180d` | 11,305.0 | Chỉ số hành vi / nhân khẩu học |
| 5 | `days_since_last_basket` | 7,620.7 | Số ngày trôi qua kể từ giỏ hàng gần nhất |
| 6 | `spend_30d` | 6,819.1 | Tổng chi tiêu 30 ngày gần nhất |
| 7 | `std_inter_trip` | 5,509.8 | Chỉ số hành vi / nhân khẩu học |
| 8 | `urgency_ratio` | 2,943.2 | Tỷ lệ quá hạn chu kỳ cá nhân (Recency / Chu kỳ trung vị) |
| 9 | `days_since_last_perishable` | 2,159.4 | Số ngày kể từ lần mua thực phẩm tươi sống cuối |
| 10 | `baskets_count_14d` | 1,912.4 | Tần suất mua sắm ngắn hạn 14 ngày |

---

## 4. Top 10 SHAP Explanations (Mean Absolute SHAP Value)

| Rank | Feature | Mean |SHAP| (Log-odds Impact) |
| :---: | :--- | :---: |
| 1 | `baskets_count_60d` | 0.3719 |
| 2 | `baskets_count_90d` | 0.2913 |
| 3 | `baskets_count_30d` | 0.2674 |
| 4 | `baskets_count_180d` | 0.2114 |
| 5 | `std_inter_trip` | 0.2077 |
| 6 | `spend_30d` | 0.1999 |
| 7 | `days_since_last_basket` | 0.1060 |
| 8 | `baskets_count_14d` | 0.0938 |
| 9 | `urgency_ratio` | 0.0907 |
| 10 | `days_since_last_perishable` | 0.0778 |
