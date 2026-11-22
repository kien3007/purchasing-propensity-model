# Purchase Propensity Model - Performance & Benchmark Report

## 1. Executive Summary & Benchmark Comparison (Out-of-Time Test Set)

| Model Architecture | ROC-AUC | Brier Skill Score | Brier Score | Log Loss | ECE | PR-AUC | Top Decile Lift | Top 20% Cumulative Gains |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM GBDT** | **0.8602** | **0.350** | **0.1362** | **0.419** | **0.0227** | **0.9351** | **1.41x** | **28.1%** |
| Logistic Regression (Linear) | 0.8556 | 0.339 | 0.1385 | 0.426 | 0.0191 | 0.9328 | 1.42x | 27.9% |
| Heuristic On-Rhythm Rule | 0.6059 | -0.400 | 0.2932 | 1.120 | 0.2094 | 0.7808 | 1.30x | 22.2% |

*Base rate on Out-Of-Time Test set: 70.14%. With a base rate this high, a random
ranker already scores PR-AUC ~ base rate and the maximum achievable top-decile lift is
1.43x, so ROC-AUC and Brier Skill Score are the primary metrics.*

---

## 2. Decile Lift Table (LightGBM)

| Decile | Households | Actual Buyers | Predicted Prob | Actual Conversion | Lift vs Base Rate | Cumulative Gains (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Decile 1 | 500 | 496 | 98.0% | 99.2% | 1.41x | 14.1% |
| Decile 2 | 500 | 488 | 96.4% | 97.6% | 1.39x | 28.1% |
| Decile 3 | 500 | 476 | 93.4% | 95.2% | 1.36x | 41.6% |
| Decile 4 | 500 | 453 | 88.5% | 90.6% | 1.29x | 54.5% |
| Decile 5 | 500 | 412 | 81.1% | 82.4% | 1.17x | 66.3% |
| Decile 6 | 500 | 352 | 70.7% | 70.4% | 1.00x | 76.3% |
| Decile 7 | 500 | 320 | 58.5% | 64.0% | 0.91x | 85.5% |
| Decile 8 | 500 | 249 | 47.8% | 49.8% | 0.71x | 92.6% |
| Decile 9 | 500 | 177 | 33.9% | 35.4% | 0.50x | 97.6% |
| Decile 10 | 500 | 84 | 17.2% | 16.8% | 0.24x | 100.0% |

---

## 3. Top 10 Feature Importance (Tree Split Gain)

| Rank | Feature Name | Total Gain Importance | Business Interpretation |
| :---: | :--- | :---: | :--- |
| 1 | `baskets_count_60d` | 82,854.6 | Chỉ số hành vi / nhân khẩu học |
| 2 | `baskets_count_90d` | 35,817.2 | Chỉ số hành vi / nhân khẩu học |
| 3 | `days_since_last_basket` | 11,912.7 | Số ngày trôi qua kể từ giỏ hàng gần nhất |
| 4 | `baskets_count_30d` | 9,216.1 | Tần suất mua sắm 30 ngày gần nhất |
| 5 | `baskets_count_180d` | 6,173.8 | Chỉ số hành vi / nhân khẩu học |
| 6 | `std_inter_trip` | 5,580.6 | Chỉ số hành vi / nhân khẩu học |
| 7 | `spend_30d` | 3,432.9 | Tổng chi tiêu 30 ngày gần nhất |
| 8 | `urgency_ratio` | 2,596.9 | Tỷ lệ quá hạn chu kỳ cá nhân (Recency / Chu kỳ trung vị) |
| 9 | `median_inter_trip` | 2,101.1 | Chu kỳ mua sắm đặc trưng của hộ gia đình |
| 10 | `days_since_last_perishable` | 1,981.1 | Số ngày kể từ lần mua thực phẩm tươi sống cuối |

---

## 4. Top 10 SHAP Explanations (Mean Absolute SHAP Value)

| Rank | Feature | Mean |SHAP| (Log-odds Impact) |
| :---: | :--- | :---: |
| 1 | `baskets_count_60d` | 0.5249 |
| 2 | `baskets_count_90d` | 0.2999 |
| 3 | `baskets_count_30d` | 0.1985 |
| 4 | `days_since_last_basket` | 0.1717 |
| 5 | `std_inter_trip` | 0.1239 |
| 6 | `spend_30d` | 0.1052 |
| 7 | `baskets_count_180d` | 0.0907 |
| 8 | `baskets_count_14d` | 0.0546 |
| 9 | `days_since_last_perishable` | 0.0538 |
| 10 | `classification_3` | 0.0459 |
