# Purchase Propensity Model - Performance & Benchmark Report

## 1. Executive Summary & Benchmark Comparison (Out-of-Time Test Set)

| Model Architecture | ROC-AUC | Brier Skill Score | Brier Score | Log Loss | ECE | PR-AUC | Top Decile Lift | Top 20% Cumulative Gains |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM GBDT** | **0.8356** | **0.336** | **0.1651** | **0.497** | **0.0099** | **0.8582** | **1.81x** | **34.8%** |
| Logistic Regression (Linear) | 0.8338 | 0.333 | 0.1660 | 0.501 | 0.0090 | 0.8562 | 1.81x | 34.6% |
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
| LightGBM GBDT | 0.8356 [0.8317, 0.8395] | 0.336 [0.328, 0.344] |
| Logistic Regression (Linear) | 0.8338 [0.8302, 0.8379] | 0.333 [0.325, 0.341] |
| Frequency-Rate Lookup (baskets_count_60d) | 0.8221 [0.8181, 0.8261] | 0.311 [0.303, 0.319] |
| Heuristic On-Rhythm Rule | 0.6602 [0.6554, 0.6652] | -0.068 [-0.079, -0.056] |
| Persistence (shopped in the last 7 days) | 0.6911 [0.6868, 0.6957] | 0.146 [0.139, 0.153] |
| Base Rate (no skill) | 0.5000 [0.5000, 0.5000] | -0.000 [-0.001, -0.000] |

**Paired bootstrap comparison** (both models scored on the same resampled rows):

| Comparison | Metric | Difference | 95% CI | p-value |
| :--- | :--- | :---: | :---: | :---: |
| LightGBM − Logistic_Regression | roc_auc | +0.0017 | [+0.0010, +0.0024] | 0.000 |
| LightGBM − Logistic_Regression | brier_skill_score | +0.0036 | [+0.0022, +0.0051] | 0.000 |
| LightGBM − Frequency_Rate_60d | roc_auc | +0.0134 | [+0.0119, +0.0151] | 0.000 |
| LightGBM − Frequency_Rate_60d | brier_skill_score | +0.0254 | [+0.0223, +0.0288] | 0.000 |
| LightGBM − Heuristic_Rule | roc_auc | +0.1754 | [+0.1702, +0.1803] | 0.000 |
| LightGBM − Heuristic_Rule | brier_skill_score | +0.4038 | [+0.3917, +0.4156] | 0.000 |
| LightGBM − Persistence_7d | roc_auc | +0.1445 | [+0.1405, +0.1484] | 0.000 |
| LightGBM − Persistence_7d | brier_skill_score | +0.1903 | [+0.1832, +0.1970] | 0.000 |

---

## 2. Decile Lift Table (LightGBM)

| Decile | Households | Actual Buyers | Predicted Prob | Actual Conversion | Lift vs Base Rate | Cumulative Gains (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decile 1 | 4,000 | 3,876 | 96.5% | 96.9% | 1.81x | 18.1% |
| Decile 2 | 4,000 | 3,572 | 89.1% | 89.3% | 1.67x | 34.8% |
| Decile 3 | 4,000 | 3,207 | 80.6% | 80.2% | 1.50x | 49.8% |
| Decile 4 | 4,000 | 2,770 | 70.8% | 69.2% | 1.29x | 62.7% |
| Decile 5 | 4,000 | 2,336 | 60.0% | 58.4% | 1.09x | 73.6% |
| Decile 6 | 4,000 | 1,888 | 48.6% | 47.2% | 0.88x | 82.4% |
| Decile 7 | 4,000 | 1,508 | 38.3% | 37.7% | 0.70x | 89.5% |
| Decile 8 | 4,000 | 1,176 | 29.2% | 29.4% | 0.55x | 95.0% |
| Decile 9 | 4,000 | 719 | 19.2% | 18.0% | 0.34x | 98.3% |
| Decile 10 | 4,000 | 355 | 8.3% | 8.9% | 0.17x | 100.0% |

---

## 3. Xếp hạng feature (Tree Gain, 10 hạng đầu)

| Rank | Feature Name | Total Gain Importance | Business Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `decayed_trips_hl30` | 279,131.7 | Số chuyến có trọng số gần đây (30 ngày) |
| 2 | `hist_hit_rate_8w` | 83,635.1 | Tỷ lệ trúng trong quá khứ (8 tuần) |
| 3 | `personal_return_prob` | 45,204.4 | Xác suất quay lại cá nhân |
| 4 | `shopping_days_28d` | 33,067.2 | Số ngày đi chợ (28 ngày) |
| 5 | `share_gaps_within_h_180d` | 7,385.0 | Tỷ lệ khoảng cách trong 7 ngày (180 ngày) |
| 6 | `std_gap_90d` | 7,154.9 | Độ dao động khoảng cách (90 ngày) |
| 7 | `expected_days_to_next_trip` | 7,152.9 | Số ngày dự kiến tới chuyến sau |
| 8 | `category_days_30d_grocery_dry` | 7,095.3 | Số ngày mua đồ khô, tạp hoá (30 ngày) |
| 9 | `classification_3` | 5,845.9 | Mức thu nhập |
| 10 | `days_since_last_dairy_eggs` | 4,656.5 | Số ngày từ lần mua sữa, trứng |

---

## 4. Xếp hạng ảnh hưởng (Mean |SHAP|, 10 hạng đầu)

| Hạng | Feature | Mức ảnh hưởng (mean |SHAP|, log-odds) |
| :---: | :--- | :---: |
| 1 | `decayed_trips_hl30` | 0.4589 |
| 2 | `personal_return_prob` | 0.2109 |
| 3 | `hist_hit_rate_8w` | 0.2012 |
| 4 | `shopping_days_28d` | 0.1659 |
| 5 | `classification_3` | 0.0788 |
| 6 | `category_days_30d_grocery_dry` | 0.0705 |
| 7 | `days_since_last_dairy_eggs` | 0.0536 |
| 8 | `expected_days_to_next_trip` | 0.0506 |
| 9 | `std_gap_90d` | 0.0501 |
| 10 | `urgency_ratio` | 0.0476 |
