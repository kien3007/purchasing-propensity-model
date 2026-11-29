# Purchase Propensity Model - Performance & Benchmark Report

## 1. Executive Summary & Benchmark Comparison (Out-of-Time Test Set)

| Model Architecture | ROC-AUC | Brier Skill Score | Brier Score | Log Loss | ECE | PR-AUC | Top Decile Lift | Top 20% Cumulative Gains |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM GBDT** | **0.8359** | **0.337** | **0.1650** | **0.497** | **0.0095** | **0.8587** | **1.81x** | **34.8%** |
| Logistic Regression (Linear) | 0.8334 | 0.331 | 0.1664 | 0.501 | 0.0166 | 0.8558 | 1.81x | 34.7% |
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
| Logistic Regression (Linear) | 0.8334 [0.8296, 0.8375] | 0.331 [0.324, 0.339] |
| Frequency-Rate Lookup (baskets_count_60d) | 0.8221 [0.8181, 0.8261] | 0.311 [0.303, 0.319] |
| Heuristic On-Rhythm Rule | 0.6602 [0.6554, 0.6652] | -0.068 [-0.079, -0.056] |
| Persistence (shopped in the last 7 days) | 0.6911 [0.6868, 0.6957] | 0.146 [0.139, 0.153] |
| Base Rate (no skill) | 0.5000 [0.5000, 0.5000] | -0.000 [-0.001, -0.000] |

**Paired bootstrap comparison** (both models scored on the same resampled rows):

| Comparison | Metric | Difference | 95% CI | p-value |
| :--- | :--- | :---: | :---: | :---: |
| LightGBM − Logistic_Regression | roc_auc | +0.0025 | [+0.0017, +0.0032] | 0.000 |
| LightGBM − Logistic_Regression | brier_skill_score | +0.0060 | [+0.0044, +0.0074] | 0.000 |
| LightGBM − Frequency_Rate_60d | roc_auc | +0.0138 | [+0.0122, +0.0154] | 0.000 |
| LightGBM − Frequency_Rate_60d | brier_skill_score | +0.0261 | [+0.0231, +0.0294] | 0.000 |
| LightGBM − Heuristic_Rule | roc_auc | +0.1757 | [+0.1705, +0.1807] | 0.000 |
| LightGBM − Heuristic_Rule | brier_skill_score | +0.4045 | [+0.3925, +0.4166] | 0.000 |
| LightGBM − Persistence_7d | roc_auc | +0.1448 | [+0.1408, +0.1487] | 0.000 |
| LightGBM − Persistence_7d | brier_skill_score | +0.1910 | [+0.1840, +0.1978] | 0.000 |

---

## 2. Decile Lift Table (LightGBM)

| Decile | Households | Actual Buyers | Predicted Prob | Actual Conversion | Lift vs Base Rate | Cumulative Gains (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decile 1 | 4,000 | 3,883 | 96.5% | 97.1% | 1.81x | 18.1% |
| Decile 2 | 4,000 | 3,556 | 89.0% | 88.9% | 1.66x | 34.8% |
| Decile 3 | 4,000 | 3,249 | 80.7% | 81.2% | 1.52x | 49.9% |
| Decile 4 | 4,000 | 2,750 | 70.8% | 68.8% | 1.28x | 62.8% |
| Decile 5 | 4,000 | 2,331 | 60.0% | 58.3% | 1.09x | 73.7% |
| Decile 6 | 4,000 | 1,900 | 48.7% | 47.5% | 0.89x | 82.5% |
| Decile 7 | 4,000 | 1,491 | 38.3% | 37.3% | 0.70x | 89.5% |
| Decile 8 | 4,000 | 1,177 | 29.2% | 29.4% | 0.55x | 95.0% |
| Decile 9 | 4,000 | 716 | 19.3% | 17.9% | 0.33x | 98.3% |
| Decile 10 | 4,000 | 354 | 8.4% | 8.8% | 0.17x | 100.0% |

---

## 3. Xếp hạng feature (Tree Gain, 10 hạng đầu)

| Rank | Feature Name | Total Gain Importance | Business Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `decayed_trips_hl30` | 271,158.4 | Số chuyến có trọng số gần đây (30 ngày) |
| 2 | `hist_hit_rate_8w` | 75,199.5 | Tỷ lệ trúng trong quá khứ (8 tuần) |
| 3 | `personal_return_prob` | 44,314.5 | Xác suất quay lại cá nhân |
| 4 | `cv_weekly_trips_12w` | 20,094.4 | CV số chuyến mỗi tuần (12 tuần) |
| 5 | `shopdays_x_recency_90d` | 15,503.6 | Số ngày đi chợ 90 ngày ÷ số ngày từ lần ghé cuối |
| 6 | `category_days_30d_grocery_dry` | 12,919.5 | Số ngày mua đồ khô, tạp hoá (30 ngày) |
| 7 | `baskets_count_30d` | 8,336.8 | Số chuyến 30 ngày |
| 8 | `std_gap_90d` | 6,035.5 | Độ dao động khoảng cách (90 ngày) |
| 9 | `share_gaps_within_h_180d` | 6,031.5 | Tỷ lệ khoảng cách trong 7 ngày (180 ngày) |
| 10 | `expected_days_to_next_trip` | 5,567.9 | Số ngày dự kiến tới chuyến sau |

---

## 4. Xếp hạng ảnh hưởng (Mean |SHAP|, 10 hạng đầu)

| Hạng | Feature | Mức ảnh hưởng (mean |SHAP|, log-odds) |
| :---: | :--- | :---: |
| 1 | `decayed_trips_hl30` | 0.4615 |
| 2 | `personal_return_prob` | 0.1963 |
| 3 | `hist_hit_rate_8w` | 0.1674 |
| 4 | `category_days_30d_grocery_dry` | 0.0979 |
| 5 | `cv_weekly_trips_12w` | 0.0727 |
| 6 | `shopdays_x_recency_90d` | 0.0637 |
| 7 | `classification_3` | 0.0561 |
| 8 | `baskets_count_30d` | 0.0541 |
| 9 | `cv_weekly_spend_26w` | 0.0490 |
| 10 | `shopping_days_14d` | 0.0474 |
