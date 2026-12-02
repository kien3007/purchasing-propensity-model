# Purchase Propensity Model - Performance & Benchmark Report

## 1. Executive Summary & Benchmark Comparison (Out-of-Time Test Set)

| Model Architecture | ROC-AUC | Brier Skill Score | Brier Score | Log Loss | ECE | PR-AUC | Top Decile Lift | Top 20% Cumulative Gains |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM GBDT** | **0.8358** | **0.337** | **0.1650** | **0.497** | **0.0105** | **0.8586** | **1.81x** | **34.8%** |
| Logistic Regression (Linear) | 0.8335 | 0.332 | 0.1662 | 0.501 | 0.0101 | 0.8556 | 1.81x | 34.6% |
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
| LightGBM GBDT | 0.8358 [0.8320, 0.8397] | 0.337 [0.329, 0.345] |
| Logistic Regression (Linear) | 0.8335 [0.8297, 0.8375] | 0.332 [0.324, 0.340] |
| Frequency-Rate Lookup (baskets_count_60d) | 0.8221 [0.8181, 0.8261] | 0.311 [0.303, 0.319] |
| Heuristic On-Rhythm Rule | 0.6602 [0.6554, 0.6652] | -0.068 [-0.079, -0.056] |
| Persistence (shopped in the last 7 days) | 0.6911 [0.6868, 0.6957] | 0.146 [0.139, 0.153] |
| Base Rate (no skill) | 0.5000 [0.5000, 0.5000] | -0.000 [-0.001, -0.000] |

**Paired bootstrap comparison** (both models scored on the same resampled rows):

| Comparison | Metric | Difference | 95% CI | p-value |
| :--- | :--- | :---: | :---: | :---: |
| LightGBM − Logistic_Regression | roc_auc | +0.0023 | [+0.0015, +0.0030] | 0.000 |
| LightGBM − Logistic_Regression | brier_skill_score | +0.0048 | [+0.0032, +0.0062] | 0.000 |
| LightGBM − Frequency_Rate_60d | roc_auc | +0.0137 | [+0.0121, +0.0153] | 0.000 |
| LightGBM − Frequency_Rate_60d | brier_skill_score | +0.0259 | [+0.0228, +0.0291] | 0.000 |
| LightGBM − Heuristic_Rule | roc_auc | +0.1756 | [+0.1703, +0.1807] | 0.000 |
| LightGBM − Heuristic_Rule | brier_skill_score | +0.4043 | [+0.3925, +0.4162] | 0.000 |
| LightGBM − Persistence_7d | roc_auc | +0.1447 | [+0.1406, +0.1487] | 0.000 |
| LightGBM − Persistence_7d | brier_skill_score | +0.1908 | [+0.1839, +0.1976] | 0.000 |

---

## 2. Decile Lift Table (LightGBM)

| Decile | Households | Actual Buyers | Predicted Prob | Actual Conversion | Lift vs Base Rate | Cumulative Gains (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decile 1 | 4,000 | 3,878 | 96.0% | 97.0% | 1.81x | 18.1% |
| Decile 2 | 4,000 | 3,577 | 89.0% | 89.4% | 1.67x | 34.8% |
| Decile 3 | 4,000 | 3,221 | 80.4% | 80.5% | 1.50x | 49.9% |
| Decile 4 | 4,000 | 2,754 | 70.2% | 68.8% | 1.29x | 62.7% |
| Decile 5 | 4,000 | 2,342 | 59.9% | 58.6% | 1.09x | 73.7% |
| Decile 6 | 4,000 | 1,867 | 49.0% | 46.7% | 0.87x | 82.4% |
| Decile 7 | 4,000 | 1,529 | 38.5% | 38.2% | 0.71x | 89.5% |
| Decile 8 | 4,000 | 1,169 | 29.6% | 29.2% | 0.55x | 95.0% |
| Decile 9 | 4,000 | 705 | 19.8% | 17.6% | 0.33x | 98.3% |
| Decile 10 | 4,000 | 365 | 9.3% | 9.1% | 0.17x | 100.0% |

---

## 3. Xếp hạng feature (Tree Gain, 10 hạng đầu)

| Rank | Feature Name | Total Gain Importance | Business Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `decayed_trips_hl30` | 648,876.4 | Số chuyến có trọng số gần đây (30 ngày) |
| 2 | `hist_hit_rate_8w` | 156,599.5 | Tỷ lệ trúng trong quá khứ (8 tuần) |
| 3 | `cv_weekly_trips_12w` | 100,049.4 | CV số chuyến mỗi tuần (12 tuần) |
| 4 | `shopdays_x_recency_90d` | 60,929.3 | Số ngày đi chợ 90 ngày ÷ số ngày từ lần ghé cuối |
| 5 | `personal_return_prob` | 42,248.7 | Xác suất quay lại cá nhân |
| 6 | `hist_hit_rate_24w` | 35,679.6 | Tỷ lệ trúng trong quá khứ (24 tuần) |
| 7 | `share_gaps_within_h_180d` | 27,077.0 | Tỷ lệ khoảng cách trong 7 ngày (180 ngày) |
| 8 | `baskets_count_30d` | 24,901.3 | Số chuyến 30 ngày |
| 9 | `category_days_30d_grocery_dry` | 14,577.1 | Số ngày mua đồ khô, tạp hoá (30 ngày) |
| 10 | `mean_gap_90d` | 13,250.5 | Khoảng cách TB giữa chuyến (90 ngày) |

---

## 4. Xếp hạng ảnh hưởng (Mean |SHAP|, 10 hạng đầu)

| Hạng | Feature | Mức ảnh hưởng (mean |SHAP|, log-odds) |
| :---: | :--- | :---: |
| 1 | `decayed_trips_hl30` | 0.5211 |
| 2 | `hist_hit_rate_8w` | 0.1704 |
| 3 | `personal_return_prob` | 0.1140 |
| 4 | `shopdays_x_recency_90d` | 0.1065 |
| 5 | `cv_weekly_trips_12w` | 0.0872 |
| 6 | `category_days_30d_grocery_dry` | 0.0661 |
| 7 | `share_gaps_within_h_180d` | 0.0591 |
| 8 | `classification_3` | 0.0541 |
| 9 | `cv_weekly_spend_26w` | 0.0480 |
| 10 | `baskets_count_30d` | 0.0414 |
