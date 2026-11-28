# Purchase Propensity Model - Performance & Benchmark Report

## 1. Executive Summary & Benchmark Comparison (Out-of-Time Test Set)

| Model Architecture | ROC-AUC | Brier Skill Score | Brier Score | Log Loss | ECE | PR-AUC | Top Decile Lift | Top 20% Cumulative Gains |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM GBDT** | **0.8358** | **0.337** | **0.1650** | **0.497** | **0.0100** | **0.8585** | **1.81x** | **34.8%** |
| Logistic Regression (Linear) | 0.8326 | 0.328 | 0.1671 | 0.503 | 0.0216 | 0.8554 | 1.81x | 34.7% |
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
| LightGBM GBDT | 0.8358 [0.8320, 0.8398] | 0.337 [0.329, 0.345] |
| Logistic Regression (Linear) | 0.8326 [0.8287, 0.8367] | 0.328 [0.321, 0.336] |
| Frequency-Rate Lookup (baskets_count_60d) | 0.8221 [0.8181, 0.8261] | 0.311 [0.303, 0.319] |
| Heuristic On-Rhythm Rule | 0.6602 [0.6554, 0.6652] | -0.068 [-0.079, -0.056] |
| Persistence (shopped in the last 7 days) | 0.6911 [0.6868, 0.6957] | 0.146 [0.139, 0.153] |
| Base Rate (no skill) | 0.5000 [0.5000, 0.5000] | -0.000 [-0.001, -0.000] |

**Paired bootstrap comparison** (both models scored on the same resampled rows):

| Comparison | Metric | Difference | 95% CI | p-value |
| :--- | :--- | :---: | :---: | :---: |
| LightGBM − Logistic_Regression | roc_auc | +0.0032 | [+0.0024, +0.0040] | 0.000 |
| LightGBM − Logistic_Regression | brier_skill_score | +0.0085 | [+0.0068, +0.0101] | 0.000 |
| LightGBM − Frequency_Rate_60d | roc_auc | +0.0137 | [+0.0122, +0.0154] | 0.000 |
| LightGBM − Frequency_Rate_60d | brier_skill_score | +0.0259 | [+0.0228, +0.0291] | 0.000 |
| LightGBM − Heuristic_Rule | roc_auc | +0.1756 | [+0.1705, +0.1806] | 0.000 |
| LightGBM − Heuristic_Rule | brier_skill_score | +0.4043 | [+0.3923, +0.4162] | 0.000 |
| LightGBM − Persistence_7d | roc_auc | +0.1447 | [+0.1408, +0.1487] | 0.000 |
| LightGBM − Persistence_7d | brier_skill_score | +0.1908 | [+0.1837, +0.1976] | 0.000 |

---

## 2. Decile Lift Table (LightGBM)

| Decile | Households | Actual Buyers | Predicted Prob | Actual Conversion | Lift vs Base Rate | Cumulative Gains (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decile 1 | 4,000 | 3,880 | 96.3% | 97.0% | 1.81x | 18.1% |
| Decile 2 | 4,000 | 3,565 | 88.8% | 89.1% | 1.67x | 34.8% |
| Decile 3 | 4,000 | 3,209 | 80.5% | 80.2% | 1.50x | 49.8% |
| Decile 4 | 4,000 | 2,780 | 70.6% | 69.5% | 1.30x | 62.8% |
| Decile 5 | 4,000 | 2,331 | 59.9% | 58.3% | 1.09x | 73.6% |
| Decile 6 | 4,000 | 1,901 | 48.5% | 47.5% | 0.89x | 82.5% |
| Decile 7 | 4,000 | 1,503 | 38.4% | 37.6% | 0.70x | 89.5% |
| Decile 8 | 4,000 | 1,155 | 29.4% | 28.9% | 0.54x | 94.9% |
| Decile 9 | 4,000 | 723 | 19.7% | 18.1% | 0.34x | 98.3% |
| Decile 10 | 4,000 | 360 | 8.4% | 9.0% | 0.17x | 100.0% |

---

## 3. Xếp hạng feature (Tree Gain, 10 hạng đầu)

| Rank | Feature Name | Total Gain Importance | Business Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `decayed_trips_hl30` | 279,433.8 | Số chuyến có trọng số gần đây (30 ngày) |
| 2 | `hist_hit_rate_8w` | 79,198.0 | Tỷ lệ trúng trong quá khứ (8 tuần) |
| 3 | `personal_return_prob` | 47,519.6 | Xác suất quay lại cá nhân |
| 4 | `shopping_days_28d` | 32,275.0 | Số ngày đi chợ (28 ngày) |
| 5 | `std_gap_90d` | 7,822.3 | Độ dao động khoảng cách (90 ngày) |
| 6 | `share_gaps_within_h_180d` | 6,825.3 | Tỷ lệ khoảng cách trong 7 ngày (180 ngày) |
| 7 | `expected_days_to_next_trip` | 6,749.9 | Số ngày dự kiến tới chuyến sau |
| 8 | `classification_3` | 5,146.0 | Mức thu nhập |
| 9 | `category_days_30d_grocery_dry` | 5,139.2 | Số ngày mua đồ khô, tạp hoá (30 ngày) |
| 10 | `elapsed_vs_median_gap_90d` | 3,858.6 | Số ngày vắng / khoảng cách trung vị |

---

## 4. Xếp hạng ảnh hưởng (Mean |SHAP|, 10 hạng đầu)

| Hạng | Feature | Mức ảnh hưởng (mean |SHAP|, log-odds) |
| :---: | :--- | :---: |
| 1 | `decayed_trips_hl30` | 0.4682 |
| 2 | `personal_return_prob` | 0.2213 |
| 3 | `hist_hit_rate_8w` | 0.1937 |
| 4 | `shopping_days_28d` | 0.1524 |
| 5 | `classification_3` | 0.0696 |
| 6 | `category_days_30d_grocery_dry` | 0.0636 |
| 7 | `std_gap_90d` | 0.0495 |
| 8 | `expected_days_to_next_trip` | 0.0460 |
| 9 | `urgency_ratio` | 0.0372 |
| 10 | `shopping_days_14d` | 0.0370 |
