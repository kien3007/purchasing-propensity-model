# Purchase Propensity Model - Performance & Benchmark Report

## 1. Executive Summary & Benchmark Comparison (Out-of-Time Test Set)

| Model Architecture | ROC-AUC | Brier Skill Score | Brier Score | Log Loss | ECE | PR-AUC | Top Decile Lift | Top 20% Cumulative Gains |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM GBDT** | **0.8359** | **0.337** | **0.1649** | **0.497** | **0.0071** | **0.8585** | **1.81x** | **34.8%** |
| Logistic Regression (Linear) | 0.8337 | 0.332 | 0.1661 | 0.501 | 0.0067 | 0.8560 | 1.81x | 34.7% |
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
| LightGBM GBDT | 0.8359 [0.8320, 0.8399] | 0.337 [0.329, 0.345] |
| Logistic Regression (Linear) | 0.8337 [0.8297, 0.8377] | 0.332 [0.325, 0.341] |
| Frequency-Rate Lookup (baskets_count_60d) | 0.8221 [0.8181, 0.8261] | 0.311 [0.303, 0.319] |
| Heuristic On-Rhythm Rule | 0.6602 [0.6554, 0.6652] | -0.068 [-0.079, -0.056] |
| Persistence (shopped in the last 7 days) | 0.6911 [0.6868, 0.6957] | 0.146 [0.139, 0.153] |
| Base Rate (no skill) | 0.5000 [0.5000, 0.5000] | -0.000 [-0.001, -0.000] |

**Paired bootstrap comparison** (both models scored on the same resampled rows):

| Comparison | Metric | Difference | 95% CI | p-value |
| :--- | :--- | :---: | :---: | :---: |
| LightGBM − Logistic_Regression | roc_auc | +0.0022 | [+0.0015, +0.0029] | 0.000 |
| LightGBM − Logistic_Regression | brier_skill_score | +0.0045 | [+0.0030, +0.0061] | 0.000 |
| LightGBM − Frequency_Rate_60d | roc_auc | +0.0137 | [+0.0122, +0.0155] | 0.000 |
| LightGBM − Frequency_Rate_60d | brier_skill_score | +0.0262 | [+0.0232, +0.0296] | 0.000 |
| LightGBM − Heuristic_Rule | roc_auc | +0.1757 | [+0.1705, +0.1806] | 0.000 |
| LightGBM − Heuristic_Rule | brier_skill_score | +0.4046 | [+0.3926, +0.4164] | 0.000 |
| LightGBM − Persistence_7d | roc_auc | +0.1448 | [+0.1409, +0.1488] | 0.000 |
| LightGBM − Persistence_7d | brier_skill_score | +0.1911 | [+0.1840, +0.1979] | 0.000 |

---

## 2. Decile Lift Table (LightGBM)

| Decile | Households | Actual Buyers | Predicted Prob | Actual Conversion | Lift vs Base Rate | Cumulative Gains (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decile 1 | 4,000 | 3,875 | 96.5% | 96.9% | 1.81x | 18.1% |
| Decile 2 | 4,000 | 3,573 | 89.0% | 89.3% | 1.67x | 34.8% |
| Decile 3 | 4,000 | 3,217 | 80.5% | 80.4% | 1.50x | 49.8% |
| Decile 4 | 4,000 | 2,758 | 70.4% | 69.0% | 1.29x | 62.7% |
| Decile 5 | 4,000 | 2,348 | 59.6% | 58.7% | 1.10x | 73.7% |
| Decile 6 | 4,000 | 1,893 | 48.1% | 47.3% | 0.88x | 82.5% |
| Decile 7 | 4,000 | 1,503 | 37.9% | 37.6% | 0.70x | 89.5% |
| Decile 8 | 4,000 | 1,157 | 28.8% | 28.9% | 0.54x | 94.9% |
| Decile 9 | 4,000 | 728 | 19.1% | 18.2% | 0.34x | 98.3% |
| Decile 10 | 4,000 | 355 | 8.2% | 8.9% | 0.17x | 100.0% |

---

## 3. Xếp hạng feature (Tree Gain, 10 hạng đầu)

| Rank | Feature Name | Total Gain Importance | Business Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `decayed_trips_hl30` | 278,623.1 | Số chuyến có trọng số gần đây (30 ngày) |
| 2 | `hist_hit_rate_8w` | 82,504.5 | Tỷ lệ trúng trong quá khứ (8 tuần) |
| 3 | `personal_return_prob` | 42,475.0 | Xác suất quay lại cá nhân |
| 4 | `shopping_days_28d` | 32,877.2 | Số ngày đi chợ (28 ngày) |
| 5 | `expected_days_to_next_trip` | 8,901.7 | Số ngày dự kiến tới chuyến sau |
| 6 | `share_gaps_within_h_180d` | 7,975.6 | Tỷ lệ khoảng cách trong 7 ngày (180 ngày) |
| 7 | `std_gap_90d` | 7,689.0 | Độ dao động khoảng cách (90 ngày) |
| 8 | `category_days_30d_grocery_dry` | 7,480.4 | Số ngày mua đồ khô, tạp hoá (30 ngày) |
| 9 | `classification_3` | 5,694.2 | Mức thu nhập |
| 10 | `max_gap_90d` | 4,206.4 | Khoảng nghỉ dài nhất (90 ngày) |

---

## 4. Xếp hạng ảnh hưởng (Mean |SHAP|, 10 hạng đầu)

| Hạng | Feature | Mức ảnh hưởng (mean |SHAP|, log-odds) |
| :---: | :--- | :---: |
| 1 | `decayed_trips_hl30` | 0.4411 |
| 2 | `hist_hit_rate_8w` | 0.2246 |
| 3 | `personal_return_prob` | 0.2032 |
| 4 | `shopping_days_28d` | 0.1648 |
| 5 | `classification_3` | 0.0787 |
| 6 | `category_days_30d_grocery_dry` | 0.0708 |
| 7 | `expected_days_to_next_trip` | 0.0584 |
| 8 | `std_gap_90d` | 0.0461 |
| 9 | `days_since_last_dairy_eggs` | 0.0419 |
| 10 | `share_gaps_within_h_180d` | 0.0419 |
