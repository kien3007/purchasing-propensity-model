# Purchase Propensity Model - Performance & Benchmark Report

## 1. Executive Summary & Benchmark Comparison (Out-of-Time Test Set)

| Model Architecture | ROC-AUC | Brier Skill Score | Brier Score | Log Loss | ECE | PR-AUC | Top Decile Lift | Top 20% Cumulative Gains |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM GBDT** | **0.8361** | **0.337** | **0.1649** | **0.497** | **0.0116** | **0.8588** | **1.81x** | **34.8%** |
| Logistic Regression (Linear) | 0.8342 | 0.333 | 0.1659 | 0.500 | 0.0124 | 0.8566 | 1.81x | 34.7% |
| Frequency-Rate Lookup (baskets_count_60d) | 0.8221 | 0.311 | 0.1715 | 0.514 | 0.0063 | 0.8356 | 1.79x | 34.1% |
| Heuristic On-Rhythm Rule | 0.6602 | -0.068 | 0.2656 | 0.918 | 0.1855 | 0.6641 | 1.45x | 25.6% |
| Persistence (shopped in the last 7 days) | 0.6911 | 0.146 | 0.2125 | 0.616 | 0.0053 | 0.6617 | 1.33x | 27.1% |
| Base Rate (no skill) | 0.5000 | -0.000 | 0.2488 | 0.691 | 0.0076 | 0.5352 | 1.02x | 20.3% |

*Base rate on Out-Of-Time Test set: 53.52%. With a base rate this high, a random
ranker already scores PR-AUC ~ base rate and the maximum achievable top-decile lift is
1.87x, so ROC-AUC and Brier Skill Score are the primary metrics.*

### 1b. Uncertainty (1,000 bootstrap resamples of the OOT test set)

| Model | ROC-AUC [95% CI] | Brier Skill Score [95% CI] |
| :--- | :---: | :---: |
| LightGBM GBDT | 0.8361 [0.8323, 0.8400] | 0.337 [0.329, 0.345] |
| Logistic Regression (Linear) | 0.8342 [0.8304, 0.8382] | 0.333 [0.326, 0.341] |
| Frequency-Rate Lookup (baskets_count_60d) | 0.8221 [0.8181, 0.8261] | 0.311 [0.303, 0.319] |
| Heuristic On-Rhythm Rule | 0.6602 [0.6554, 0.6652] | -0.068 [-0.079, -0.056] |
| Persistence (shopped in the last 7 days) | 0.6911 [0.6868, 0.6957] | 0.146 [0.139, 0.153] |
| Base Rate (no skill) | 0.5000 [0.5000, 0.5000] | -0.000 [-0.001, -0.000] |

**Paired bootstrap comparison** (both models scored on the same resampled rows):

| Comparison | Metric | Difference | 95% CI | p-value |
| :--- | :--- | :---: | :---: | :---: |
| LightGBM − Logistic_Regression | roc_auc | +0.0019 | [+0.0011, +0.0026] | 0.000 |
| LightGBM − Logistic_Regression | brier_skill_score | +0.0039 | [+0.0024, +0.0053] | 0.000 |
| LightGBM − Frequency_Rate_60d | roc_auc | +0.0139 | [+0.0124, +0.0156] | 0.000 |
| LightGBM − Frequency_Rate_60d | brier_skill_score | +0.0263 | [+0.0232, +0.0296] | 0.000 |
| LightGBM − Heuristic_Rule | roc_auc | +0.1759 | [+0.1706, +0.1810] | 0.000 |
| LightGBM − Heuristic_Rule | brier_skill_score | +0.4047 | [+0.3928, +0.4168] | 0.000 |
| LightGBM − Persistence_7d | roc_auc | +0.1450 | [+0.1409, +0.1489] | 0.000 |
| LightGBM − Persistence_7d | brier_skill_score | +0.1912 | [+0.1842, +0.1980] | 0.000 |

---

## 2. Decile Lift Table (LightGBM)

| Decile | Households | Actual Buyers | Predicted Prob | Actual Conversion | Lift vs Base Rate | Cumulative Gains (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decile 1 | 4,000 | 3,882 | 95.7% | 97.0% | 1.81x | 18.1% |
| Decile 2 | 4,000 | 3,571 | 88.6% | 89.3% | 1.67x | 34.8% |
| Decile 3 | 4,000 | 3,225 | 80.2% | 80.6% | 1.51x | 49.9% |
| Decile 4 | 4,000 | 2,768 | 70.1% | 69.2% | 1.29x | 62.8% |
| Decile 5 | 4,000 | 2,354 | 59.8% | 58.9% | 1.10x | 73.8% |
| Decile 6 | 4,000 | 1,861 | 49.0% | 46.5% | 0.87x | 82.5% |
| Decile 7 | 4,000 | 1,512 | 38.5% | 37.8% | 0.71x | 89.6% |
| Decile 8 | 4,000 | 1,168 | 29.9% | 29.2% | 0.55x | 95.0% |
| Decile 9 | 4,000 | 711 | 20.2% | 17.8% | 0.33x | 98.3% |
| Decile 10 | 4,000 | 355 | 9.3% | 8.9% | 0.17x | 100.0% |

---

## 3. Xếp hạng feature (Tree Gain, 10 hạng đầu)

| Rank | Feature Name | Total Gain Importance | Business Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `decayed_trips_hl30` | 607,364.6 | Số chuyến có trọng số gần đây (30 ngày) |
| 2 | `hist_hit_rate_8w` | 259,624.9 | Tỷ lệ trúng trong quá khứ (8 tuần) |
| 3 | `shopdays_x_recency_90d` | 62,649.2 | Số ngày đi chợ 90 ngày ÷ số ngày từ lần ghé cuối |
| 4 | `personal_return_prob` | 51,345.7 | Xác suất quay lại cá nhân |
| 5 | `hist_hit_rate_24w` | 34,733.4 | Tỷ lệ trúng trong quá khứ (24 tuần) |
| 6 | `cv_weekly_trips_12w` | 27,136.3 | CV số chuyến mỗi tuần (12 tuần) |
| 7 | `share_gaps_within_h_180d` | 24,174.9 | Tỷ lệ khoảng cách trong 7 ngày (180 ngày) |
| 8 | `baskets_count_30d` | 23,398.2 | Số chuyến 30 ngày |
| 9 | `mean_gap_90d` | 21,497.5 | Khoảng cách TB giữa chuyến (90 ngày) |
| 10 | `category_days_30d_grocery_dry` | 10,030.3 | Số ngày mua đồ khô, tạp hoá (30 ngày) |

---

## 4. Xếp hạng ảnh hưởng (Mean |SHAP|, 10 hạng đầu)

| Hạng | Feature | Mức ảnh hưởng (mean |SHAP|, log-odds) |
| :---: | :--- | :---: |
| 1 | `decayed_trips_hl30` | 0.5105 |
| 2 | `hist_hit_rate_8w` | 0.1997 |
| 3 | `personal_return_prob` | 0.1258 |
| 4 | `shopdays_x_recency_90d` | 0.1010 |
| 5 | `category_days_30d_grocery_dry` | 0.0549 |
| 6 | `baskets_count_30d` | 0.0500 |
| 7 | `share_gaps_within_h_180d` | 0.0488 |
| 8 | `cv_weekly_trips_12w` | 0.0465 |
| 9 | `classification_3` | 0.0462 |
| 10 | `cv_weekly_spend_26w` | 0.0388 |
