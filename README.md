# 🛒 Mô Hình Dự Đoán Xác Suất Mua Hàng Hộ Gia Đình (Household Purchase Propensity Model)
### Phân Tích Thực Nghiệm & Học Máy Trên Bộ Dữ Liệu Dunnhumby - The Complete Journey (2.6 Triệu Giao Dịch, 2,500 Hộ Gia Đình)

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: Passing](https://img.shields.io/badge/pytest-20%20passed-brightgreen.svg)]()
[![Model: LightGBM](https://img.shields.io/badge/Model-LightGBM%20GBDT-orange.svg)]()
[![ROC-AUC: 0.866](https://img.shields.io/badge/ROC--AUC-0.866-green.svg)]()
[![Brier Skill Score: 0.37](https://img.shields.io/badge/Brier%20Skill%20Score-0.37-blue.svg)]()

---

## 📌 1. Đặt Vấn Đề Kinh Doanh & Định Nghĩa Bài Toán

Trong ngành bán lẻ hiện đại (Supermarket & FMCG Retail), thấu hiểu và dự đoán chính xác khi nào khách hàng sẽ quay lại mua sắm là chìa khóa sống còn để:
- **Tối ưu hóa ngân sách tiếp thị (Marketing ROI)**: Tránh phát voucher cào bằng cho nhóm khách chắc chắn quay lại tự nhiên.
- **Kích hoạt đúng nhóm chuyển đổi (Persuadable Segment)**: Tập trung nguồn lực vào nhóm khách hàng đang lưỡng lự hoặc có dấu hiệu giãn cách chu kỳ mua.
- **Quản lý chuỗi cung ứng hàng tươi sống (Fresh Inventory Management)**: Dự báo sức mua ngắn hạn để giảm tỷ lệ hao hụt hàng cận hạn.

### 🎯 Phát biểu bài toán (Mathematical Formulation):
Dự đoán xác suất hộ gia đình $h \in \{1, 2, \dots, 2500\}$ sẽ phát sinh **ít nhất một lượt đi chợ/mua sắm hợp lệ ($> \$0$)** trong khoảng thời gian tương lai $\Delta t = 14$ ngày kể từ một mốc thời gian chốt sổ quan sát bất kỳ ($t_0$):

$$Y_{h, t_0} = \begin{cases} 1 & \text{nếu } \exists \text{ trip của hộ } h \text{ trong khoảng } (t_0, t_0 + 14] \\ 0 & \text{ngược lại} \end{cases}$$

### 🛡️ Ba Nguyên Tắc Thiết Kế Cốt Lõi:
1. **Cam kết 100% Số Liệu Thực Tế (Zero Hallucination)**: Toàn bộ số liệu, tỷ lệ phần trăm và thông số trong dự án đều được trích xuất và tính toán trực tiếp từ 2,595,732 dòng giao dịch thực tế của Dunnhumby.
2. **Kỷ Luật Point-in-Time Tuyệt Đối (Zero Future Leakage)**: Mọi biến số và tính năng (features) tại thời điểm $t_0$ chỉ được phép sử dụng dữ liệu phát sinh tính đến hết ngày $t_0$ ($DAY \le t_0$). Nghiêm cấm dùng Cross-Validation ngẫu nhiên trên toàn bộ tập dữ liệu (dễ gây rò rỉ thông tin tương lai).
3. **Diễn Giải Trực Quan Cho Cả Người Trong Ngành Lẫn Ngoài Ngành**: Mọi kết luận phân tích đều tuân thủ công thức 3 mảnh: **Hiện tượng đời thường + Con số neo thực tế + Hành động cụ thể**.

### 📋 Kết Quả Chính (Tóm Tắt)
- **LightGBM** đạt ROC-AUC **0.866** trên tập test ngoài thời gian (7 mốc, 17,500 lượt; Brier Skill Score 0.366) và **0.872 ± 0.011** trung bình qua backtest 7 mốc thời gian. Xác suất dự báo sát thực tế (ECE ≈ 1.2%).
- **Thiết kế lấy mẫu**: các mốc chốt cách nhau **14 ngày, bằng đúng cửa sổ nhãn**, nên mọi ngày 201–704 được dùng làm nhãn đúng một lần (không chồng, không bỏ sót); tính năng dùng **toàn bộ lịch sử** trước mốc chốt.
- **Kho 104 tính năng → chọn 75**: 27 tính năng lõi + 77 tính năng nghiên cứu (20 nhóm). Bước chọn tính năng (xếp hạng theo độ quan trọng, chọn trên Validation, xác nhận bằng backtest) giữ 75 tính năng, tốt hơn bộ 27 lõi ở cả ROC-AUC (6/7 fold) lẫn Brier Skill Score.
- **Tín hiệu mạnh nhất là độ đều đặn đi chợ**: tỷ lệ tuần có đi chợ trong 12 tuần, số ngày đi chợ trong 28 ngày và xác suất quay lại cá nhân chiếm 57% Tree Gain.
- **LightGBM nhỉnh hơn Logistic Regression** (+0.0015 ROC-AUC trên Test, có ý nghĩa thống kê; +0.0009 trên backtest, thắng 5/7 fold). Với bộ tính năng mới, Logistic gần như đuổi kịp và vẫn là lựa chọn hợp lý nếu cần mô hình dễ giải thích.
- **Tính đúng đắn được kiểm chứng**: kết quả tái lập khi chạy lại; mọi tính năng (cả 104) tại $t_0$ giống hệt khi cắt bỏ dữ liệu sau $t_0$; 20/20 test vượt qua.
- **Cửa sổ 14 ngày được giữ nguyên**: cửa sổ 7 ngày cho dự báo kém hơn (ROC-AUC backtest 0.841 so với 0.872).

---

## 🏗️ 2. Kiến Trúc Dự Án & Cấu Trúc Mã Nguồn

```text
purchasing-propensity-model/
├── .venv/                       # Môi trường ảo Python độc lập (git-ignored)
├── data/                        # Dữ liệu trung gian & cache (git-ignored)
├── docs/                        # Tài liệu nghiệp vụ, slide thuyết trình & báo cáo chuyên sâu
│   ├── purchase_propensity_checklist.md  # Master Blueprint & Checklist kiểm toán
│   ├── presentation/                     # Slide thuyết trình LaTeX Beamer widescreen 16:9
│   │   ├── eda_data_quality_presentation.tex    # Deck EDA & chất lượng dữ liệu (23 slide)
│   │   ├── eda_data_quality_presentation.pdf
│   │   ├── eda_presentation_script.md          # Kịch bản thuyết minh MC/Diễn giả cho deck EDA
│   │   ├── presentation.tex                    # Deck toàn trình (cùng khuôn deck EDA: 1 hình + 1 kết luận, ngôn ngữ phổ thông)
│   │   └── presentation.pdf
│   └── reports/
│       ├── model_performance_summary.md  # Báo cáo hiệu năng mô hình (kèm bootstrap CI & kiểm định ghép cặp)
│       ├── model_performance_summary.json
│       ├── backtest_summary.md           # Backtest cuốn chiếu 7 mốc (+ backtest_folds.csv)
│       ├── feature_ablation.md           # Ablation 20 nhóm tính năng nghiên cứu (+ feature_ablation.csv)
│       ├── backtest_comparisons.csv      # So sánh ghép cặp giữa các mô hình trên backtest (đầu vào hình 33)
│       ├── experiments/                  # Thí nghiệm: chọn tính năng, độ dài lịch sử, khoảng cách mốc, siêu tham số, cửa sổ 7 vs 14 ngày
│       └── figures/                      # Biểu đồ: 21 hình EDA bởi eda_deck_figures.py; 13–18, 33–34 bởi model_figures.py
├── models/                      # Mô hình LightGBM đã huấn luyện (.joblib, git-ignored)
├── notebooks/                   # Chuỗi 5 Jupyter Notebooks tương tác hoàn chỉnh
│   ├── 01_eda_and_data_quality.ipynb             # Kiểm toán 8 bảng dữ liệu & phân tích chuyên sâu
│   ├── 02_point_in_time_feature_engineering.ipynb  # Kỷ luật Point-in-Time & trích xuất tính năng (minh họa nhóm lõi)
│   ├── 03_model_training_and_benchmarking.ipynb  # Benchmark Heuristic vs Logistic vs LightGBM
│   ├── 04_business_impact_and_decile_lift.ipynb  # Phân tầng 10 phân vị Decile Lift & ROI Marketing
│   └── 05_model_explainability_and_shap.ipynb    # Giải thích toàn cục qua Tree Gain, SHAP & Playbook CRM
├── sample_data/                 # Thư mục chứa 8 file CSV gốc từ Dunnhumby
├── src/                         # Gói mã nguồn Python chuẩn mực (Clean Architecture)
│   ├── config/settings.py       # Cấu hình cửa sổ thời gian, đường dẫn, siêu tham số
│   ├── data/loader.py           # Ingestion tối ưu RAM (downcasting) & tổng hợp giỏ hàng
│   ├── features/
│   │   ├── time_windows.py      # Sinh nhãn Point-in-Time trượt qua các mốc thời gian
│   │   ├── feature_builder.py   # 104 tính năng: 27 lõi + 77 nghiên cứu (20 nhóm, opt-in)
│   │   └── production.py        # 75 tính năng được chọn cho mô hình chính + bộ dựng kho tính năng
│   ├── models/
│   │   ├── baselines.py         # Heuristic (Urgency Ratio), quy tắc tần suất & Logistic Regression (one-hot)
│   │   └── trainer.py           # LightGBM GBDT + Early Stopping + SHAP
│   ├── evaluation/
│   │   ├── metrics.py           # PR-AUC, ROC-AUC, Brier Score, ECE, Decile Lift Table
│   │   └── statistics.py        # Bootstrap CI & kiểm định bootstrap ghép cặp
│   ├── experiments/             # Thí nghiệm tái lập được (feature_screening, feature_selection, window_design, hyperparameter_search, feature_backtest, horizon_sensitivity)
│   ├── pipelines/
│   │   ├── train_pipeline.py    # Luồng huấn luyện, kiểm thử và xuất báo cáo tự động
│   │   ├── backtest.py          # Backtest cuốn chiếu 7 mốc thời gian
│   │   └── feature_ablation.py  # Thí nghiệm ablation 20 nhóm tính năng nghiên cứu
│   └── reporting/
│       ├── eda_stats.py         # Thống kê EDA tính trực tiếp từ dữ liệu (nguồn duy nhất cho số liệu trên slide)
│       ├── eda_deck_figures.py  # Vẽ lại 21 biểu đồ EDA dùng trong deck từ eda_stats
│       ├── eda_figures.py       # Vẽ lại 4 biểu đồ EDA đã hiệu đính (urgency dùng trong deck; tuần, đồ tươi, chiến dịch để tham khảo)
│       └── model_figures.py     # Vẽ lại các biểu đồ mô hình cho slide (ROC + CI, backtest, ablation…)
├── tests/
│   └── test_data_quality.py     # 15 unit tests + 5 integration tests (chống rò rỉ, thống kê, data contracts, số liệu slide EDA)
├── pyproject.toml               # Khai báo dependency và cấu hình pytest
├── .gitignore                   # Loại trừ file lớn, scripts nội bộ và môi trường ảo
└── README.md                    # Tài liệu hướng dẫn tổng quan dự án
```

---

## 📊 3. Khám Phá Dữ Liệu & Các Phát Hiện Nghiệp Vụ Cốt Lõi (EDA)

Bộ dữ liệu Dunnhumby gồm 8 bảng quan hệ đã được kiểm toán toàn diện:
- **Giao dịch**: 2,595,732 dòng -> 276,484 giỏ hàng thô.
- **Làm sạch**: Loại bỏ 942 giao dịch số tiền âm/trả hàng -> **275,542 giỏ hàng hợp lệ ($> \$0$)**.
- **Độ phủ khách hàng**: Đủ 2,500 hộ gia đình trải dài qua 711 ngày quan sát (~102 tuần), không ai bị bỏ sót.

### 🌟 10 Căn Cứ Thực Nghiệm Nền Tảng:
1. **Căn cứ chọn cửa sổ 14 ngày**: Chu kỳ đi chợ có trung vị 2.0 ngày, trung bình 5.67 ngày; 82.0% khách quay lại trong 7 ngày và 92.4% trong 14 ngày. Cửa sổ 14 ngày cân bằng giữa khả năng phân hóa hành vi và độ trễ vận hành chiến dịch; thử nghiệm cửa sổ 7 ngày cho dự báo kém hơn (xem mục 4c).
2. **Phân phối giá trị giỏ hàng (Log-Normal)**: Đa số đi chợ hết \$17.18 (trung vị), nhưng các giỏ lớn kéo trung bình lên \$29.24. Phân phối lệch phải mạnh: mô hình cây (LightGBM) không bị ảnh hưởng, còn với mô hình tuyến tính nên cân nhắc biến đổi $\ln(1 + \text{Spend})$ để nén ngoại lai (hiện pipeline chỉ dùng chuẩn hóa Standard Scaler).
3. **Tương tác Độ trễ (Recency) & Tần suất (Frequency)**: Khách vừa đi chợ trong 3 ngày có xác suất quay lại 88.5%, nhưng vắng >30 ngày chỉ còn 24.0% (trung bình 5 mốc chốt). Tần suất chi phối mạnh hơn độ trễ: khách đi ≥16 lần/90 ngày dù vắng 15–30 ngày vẫn quay lại 77.4%, còn khách 1–5 lần vừa ghé 0–3 ngày chỉ 47.3%.
4. **Độ rộng ngành hàng & chi tiêu (Category Breadth & Spend)**: Trong cùng tầng tần suất vừa (6–15 giỏ/90 ngày), mua ≥11 ngành hàng có xác suất quay lại 84.3% so với 65.4% ở hộ mua 1–4 ngành; chi tiêu cũng cho mức chênh tương tự (63.7% → 84.5%). Ablation (mục 6b) cho thấy cả hai không thêm sức dự báo khi đã có các biến tần suất.
5. **Hàng tươi sống - Chỉ báo nhịp tiêu dùng**: *Định nghĩa* (dùng chung cho EDA và mô hình, xem `perishable_mask` trong `src/data/loader.py`): hàng hạn dùng vài ngày đến khoảng 2 tuần, gồm 7 nhóm: rau củ quả, thịt tươi, thịt đóng gói, hải sản, đồ nguội & quầy salad, bánh mì & bánh ngọt, và sữa/phô mai/sữa chua/bơ/trứng (tách từ ngành GROCERY vì dữ liệu không có ngành sữa riêng); đồ đông lạnh, đồ hộp, đồ khô không tính. Hàng tươi chiếm 34.8% doanh thu, có mặt trong 64.1% giỏ hàng. Khách vừa mua đồ tươi trong 3 ngày đạt 89.2% quay lại; tỷ lệ giảm dần còn 62.2% khi 15–30 ngày chưa mua, và 30.9% khi quá 30 ngày. Lưu ý: giỏ có đồ tươi thường là chuyến mua lớn nên lần đi chợ kế tiếp đến muộn hơn (trung vị 3 so với 2 ngày).
6. **Chiến dịch tiếp thị & Phiếu giảm giá**: Hộ đang có chiến dịch tại thời điểm quan sát có xác suất quay lại 86.8–90.3% (Loại A/B/C), so với 59.9% khi không có. Đây là **tương quan, chưa phải nhân quả**: hộ được nhắm chiến dịch vốn đã đi chợ 151 lần trong 2 năm, so với 39 lần ở hộ không được nhắm. Tỷ lệ đổi phiếu của chiến dịch Loại A (16.0%) gấp đôi Loại B (7.9%) và Loại C (7.7%).
7. **Nhóm thông tin khuyết thiếu (UNKNOWN)**: 1,699 hộ không khai báo nhân khẩu học có tỷ lệ quay lại chỉ 57.7%, so với 90.9% ở nhóm khai báo, và đi chợ ít hơn hẳn (80 so với 175 chuyến). Dữ liệu khuyết **không** ngẫu nhiên. Vẫn giữ 100% mẫu với nhãn `UNKNOWN`: loại bỏ sẽ làm mô hình chỉ học hành vi của khách trung thành, và bản thân việc thiếu thông tin là một tín hiệu.
8. **Phân khúc khách hàng RFM** (R = số ngày từ lần mua cuối, F = số chuyến, M = tổng chi tiêu 2 năm; 6 nhóm theo quy tắc ngưỡng, xem `rfm_segments` trong `src/reporting/eda_stats.py`): 541 hộ VIP (trung vị R 2 ngày, F 199 chuyến, M \$6,926) gánh 54.3% doanh thu. 52 hộ "Nguy cơ rời bỏ" có F và M gần VIP (108 chuyến, \$4,041; tổng \$244K trong 2 năm) nhưng đã vắng trung vị 60 ngày: ưu tiên chiến dịch win-back (khoảng \$120K/năm nếu họ quay lại mức mua cũ).
9. **Mức độ tập trung doanh thu (Lorenz & Gini)**: Hệ số Gini = 0.5028. Cần tới 44% số hộ gia đình để tạo ra 80% doanh thu, chứng minh ngành hàng tiêu dùng thiết yếu không tuân theo quy luật Pareto 80/20 cực đoan.
10. **Tỷ trọng thâm nhập nhãn hàng riêng (Private Label)**: Nhãn hàng riêng chiếm 51.6% doanh số ngành bánh (PASTRY), nhưng mới đạt 5.0% ở quầy thịt tươi và 9.5% ở quầy mỹ phẩm/gia dụng (DRUG GM): dư địa để thử mở rộng nhãn riêng (dữ liệu không có giá vốn nên không định lượng được lợi nhuận).

### 🔬 6 Phát Hiện Chuyên Sâu Mới (Deep-Dive Insights):
1. **Kiểm toán chuỗi thời gian mở rộng mẫu (Panel Onboarding)**: 20 tuần đầu là giai đoạn tuyển mẫu: số hộ hoạt động trung bình 390 hộ/tuần (tuần 1–10) → 1,156 (tuần 11–20) → 1,322 (tuần 21–102); doanh thu tương ứng \$22.5K → \$69.0K → \$87.1K/tuần. Cần phân tích theo nhóm gia nhập (cohort) để tránh nhầm lẫn sự mở rộng mẫu với tăng trưởng thực tế của siêu thị.
2. **Nhịp mua đều đặn (Inter-purchase Regularity)**: Tại mốc Ngày 630, trong 2,434 hộ có ≥5 khoảng cách giữa các ngày đi chợ, nhóm đều đặn ($CV \le 0.65$) có xác suất quay lại 14 ngày **84.0%**, cao hơn **18.7 điểm %** so với nhóm thất thường ($CV > 0.85$, **65.4%**).
3. **Tách biệt giỏ xăng (KIOSK-GAS)**: Trong 22,056 giỏ hàng có xăng, có tới **95.8% (21,134 giỏ) chỉ mua xăng đơn thuần** với AOV \$24.82. Trong khi đó, giỏ thực phẩm 1 ngành hàng chỉ có AOV \$8.88. Việc tách riêng trạm xăng giúp định giá đúng giá trị thực của chuyến đi chợ.
4. **Cơ hội bán chéo sản phẩm vi mô (Cross-sell Affinities)**:
   - *Mì khô/Pasta $\to$ Sốt mì*: Xuất hiện trong 6,423 giỏ, tỷ lệ đính kèm đạt **45.8%** (gấp **10.8 lần** tỷ lệ nền 4.3%).
   - *Giấy vệ sinh $\to$ Khăn giấy cuộn*: Xuất hiện trong 3,743 giỏ, tỷ lệ đính kèm đạt **27.5%** (gấp **7.4 lần** tỷ lệ nền 3.7%).
   - *Phô mai $\to$ Thịt nguội*: Xuất hiện trong 11,420 giỏ, tỷ lệ đính kèm đạt **24.4%** (gấp **2.8 lần** tỷ lệ nền 8.6%).
5. **Cấu trúc chiết khấu niêm yết (Markdowns)**: Quầy tạp hóa chiếm số tiền giảm giá lớn nhất (\$817.5K / 58.5% của \$1.40M), nhưng thịt tươi, thịt đóng gói và hải sản đóng gói chịu mức giảm giá sâu nhất (**22.5% – 25.3%**); riêng hai ngành thịt đã tiêu tốn \$296K $\to$ Cần ưu tiên rà soát lại chính sách định giá và bảo quản hàng tươi sống.
6. **Hiệu ứng phiếu giảm giá trong cùng hộ gia đình (Within-Household Lift)**: So sánh trên 1,856 hộ có cả hai loại giao dịch, giá trị giỏ hàng trung bình (theo từng hộ) khi dùng coupon đạt **\$63.43**, gấp **2.04 lần** khi không dùng (**\$31.09**); 87.2% số hộ có giỏ coupon lớn hơn. Coupon gắn với giỏ lớn hơn ngay trong cùng một hộ, nên chênh lệch không chỉ do khách giàu dùng coupon nhiều hơn (dù vẫn là tương quan).

---

## 🔬 4. Kết Quả Kiểm Thử & So Sánh Benchmark (Out-of-Time Test Set)

**Quy trình**: dựng dữ liệu theo mốc chốt (bảng dưới) → xây kho 104 tính năng → chọn cấu hình LightGBM trên Validation (mục 4a) → chọn 75 tính năng bằng chính LightGBM đó (mục 6b) → huấn luyện mô hình cuối trên 75 tính năng → đánh giá trên Test và backtest (mục 4, 4b) → giải thích bằng SHAP (mục 6).

**Chia tập theo thời gian, trên một lưới mốc chốt cách nhau 14 ngày:**

| Tập | Mốc chốt $t_0$ | Số dòng | Tỷ lệ mua | Vai trò |
| :--- | :--- | :---: | :---: | :--- |
| Train | 200, 214, …, 494 (22 mốc) | 55,000 | 67.97% | Huấn luyện |
| Validation | 508, 522, …, 592 (7 mốc) | 17,500 | 68.87% | Early stopping, chọn siêu tham số, chọn tính năng |
| Test (OOT) | 606, 620, …, 690 (7 mốc) | 17,500 | 68.83% | Đánh giá cuối, chỉ dùng một lần |

- Mỗi dòng là một cặp (hộ, mốc chốt). Tính năng dùng **toàn bộ lịch sử** đến $t_0$; nhãn là có đi chợ trong $(t_0, t_0 + 14]$ hay không.
- Mốc cách nhau 14 ngày = độ dài cửa sổ nhãn: các cửa sổ nhãn nối liền nhau, **mọi ngày 201–704 làm nhãn đúng một lần**.
- Nhãn của tập trước kết thúc đúng vào mốc đầu tiên của tập sau (ví dụ mốc train cuối 494 → nhãn đến ngày 508 = mốc validation đầu). Tại mốc đó những ngày này đã là lịch sử, không bao giờ chạm vào nhãn của tập sau.

### Bảng So Sánh Các Kiến Trúc Mô Hình:

| Kiến trúc mô hình | ROC-AUC [95% CI] | Brier Skill Score ↑ [95% CI] | Brier ↓ | Log Loss ↓ | ECE ↓ | PR-AUC | Top 20% Gains |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🌲 **LightGBM GBDT** (cây nông, 75 tính năng) | **0.8657** [0.860, 0.871] | **0.366** [0.352, 0.378] | **0.1361** | **0.416** | **0.0117** | **0.9354** | **28.7%** |
| 📈 Logistic Regression (75 tính năng, số + one-hot nhân khẩu) | 0.8642 [0.859, 0.869] | 0.361 [0.347, 0.374] | 0.1371 | 0.420 | 0.0174 | 0.9343 | 28.6% |
| 📏 Heuristic "đúng nhịp" (urgency ≤ 1.2) | 0.6982 [0.690, 0.707] | −0.214 [−0.243, −0.188] | 0.2605 | 1.018 | 0.1965 | 0.8165 | 24.6% |

*Khoảng tin cậy 95% từ 1,000 lần bootstrap trên tập Test (17,500 lượt). LightGBM: `max_depth=3`, `num_leaves=8`, `min_child_samples=400`, `subsample=0.7`, `colsample_bytree=0.95`, `learning_rate=0.03`, early stopping (323 cây).*

**Kiểm định bootstrap ghép cặp** (hai mô hình được chấm trên cùng các mẫu bootstrap, nên nhiễu chung triệt tiêu):

| So sánh | Δ ROC-AUC [95% CI] | Δ Brier Skill Score [95% CI] |
| :--- | :---: | :---: |
| LightGBM − Logistic Regression | **+0.0015** [+0.0005, +0.0025] | **+0.005** [+0.002, +0.007] |
| LightGBM − Heuristic | +0.168 [+0.160, +0.176] | +0.580 [+0.555, +0.606] |

> [!IMPORTANT]
> **Đọc kết quả một cách trung thực:**
> - **PR-AUC không phải chỉ số chính**: với tỷ lệ mua cơ sở 69%, PR-AUC của một mô hình ngẫu nhiên đã ≈ 0.69, và Top Decile Lift tối đa về lý thuyết chỉ là $1/0.6883 \approx 1.45\times$. Vì vậy dự án ưu tiên **ROC-AUC** và **Brier Skill Score** (mức cải thiện Brier so với việc luôn đoán tỷ lệ cơ sở).
> - **LightGBM tốt hơn Logistic Regression một cách nhỏ nhưng thật trên Test**: chênh lệch +0.0015 ROC-AUC nằm hoàn toàn trên 0. Trên backtest (mục 4b) LightGBM thắng 5/7 fold nhưng không fold nào có ý nghĩa riêng: hai mô hình gần như ngang nhau.
> - **So sánh công bằng**: hai mô hình dùng cùng dữ liệu, cùng 75 tính năng. Logistic điền giá trị thiếu bằng trung vị, chuẩn hóa và one-hot nhân khẩu học; LightGBM dùng giá trị gốc và tự xử lý giá trị thiếu, biến phân loại. LightGBM dùng Validation để dừng sớm và đã được tinh chỉnh; Logistic dùng tham số mặc định (C = 1.0).
> - **Xác suất đầu ra sát thực tế** (ECE ≈ 1.2%). Đã thử thêm hiệu chuẩn Isotonic: không cải thiện đáng kể, nên đã loại bỏ.

---

## 🔎 4a. Kiểm Toán Toàn Trình & Các Lỗi Đã Sửa

Toàn bộ quy trình được chạy lại từ đầu (xóa cache): kết quả **tái lập giống hệt đến từng chữ số**. Các số liệu EDA chính (275,542 giỏ; AOV \$29.24 / trung vị \$17.18; chu kỳ TB 5.67 ngày; 82.0% / 92.4% quay lại trong 7 / 14 ngày; Gini 0.5028; 44% hộ tạo 80% doanh thu) được tính lại độc lập và khớp. Kiểm toán phát hiện và sửa các lỗi sau:

| Vấn đề | Ảnh hưởng | Cách sửa |
| :--- | :--- | :--- |
| **50,257 giỏ thứ hai trong cùng ngày** tạo chu kỳ 0 ngày, nên `urgency_ratio` lên tới **17.9 triệu** | Méo heuristic và thang đo của Logistic Regression | Chu kỳ tính giữa các **ngày đi chợ phân biệt** (như EDA) |
| **Hộ không có lịch sử** (3.4% số dòng, tỷ lệ mua thật 8.5%) có `urgency` ≈ 1.0, bị chấm như "đúng nhịp" (57%) | Heuristic xếp hạng sai nhóm này | Hộ chưa có chu kỳ được so với chu kỳ trung vị toàn bộ hộ tại $t_0$ |
| Cửa sổ "30 ngày" thực tế phủ 31 ngày (`>=`), không thống nhất giữa các nhóm | Định nghĩa không chính xác | Mọi cửa sổ N ngày dùng $t_0 - N < DAY \le t_0$ |
| ECE bỏ sót dự báo đúng bằng 1.0 | Tiềm ẩn | Gán vào bin cuối |

**Tác động**: Heuristic ROC-AUC 0.606 → **0.644**, Brier Skill Score −0.400 → −0.249; ECE của LightGBM 2.4% → 2.1% (sau khi thống nhất định nghĩa đồ tươi sống: 2.3%). LightGBM/Logistic gần như không đổi về xếp hạng.

**Kiểm định chống rò rỉ mạnh nhất** (test tích hợp): tính toàn bộ 104 tính năng (lõi + nghiên cứu) tại $t_0 = 400$ từ dữ liệu đầy đủ và từ dữ liệu bị cắt tại $t_0$. Hai kết quả **giống hệt nhau**.

**Tinh chỉnh siêu tham số**: tìm ngẫu nhiên 30 cấu hình, chọn trên Validation. ROC-AUC Validation chỉ dao động 0.8688–0.8705 (trên 27 tính năng lõi), tức cấu hình mô hình không phải nút thắt. Cấu hình cây nông được chọn có ROC-AUC không đổi trên backtest (+0.0001, 4/7 fold) nhưng **Brier Skill Score tốt hơn** (0.366 → 0.378, 5/7 fold) và mô hình đơn giản hơn nhiều (độ sâu 3 thay vì 6). Chi tiết: [`docs/reports/experiments/`](docs/reports/experiments/) (`python -m src.experiments.hyperparameter_search`).

---

## 📆 4b. Backtest Cuốn Chiếu (Rolling-Origin, 7 Mốc Thời Gian)

Một tập test duy nhất chưa đủ để kết luận. Mỗi fold huấn luyện lại toàn bộ mô hình chỉ bằng dữ liệu quá khứ, trên cùng lưới 14 ngày: train ở các mốc 200, 214, …, T−28; early stopping ở T−14; test ở mốc T (T = 508, 536, …, 676). Fold có 52,500–82,500 dòng train.

| Mô hình | ROC-AUC (TB ± std, 7 fold) | Brier Skill Score (TB ± std) |
| :--- | :---: | :---: |
| 🌲 **LightGBM** (75 tính năng) | **0.8722 ± 0.0107** | **0.379 ± 0.028** |
| 📈 Logistic Regression (75 tính năng) | 0.8713 ± 0.0112 | 0.378 ± 0.030 |
| 🔢 Quy tắc tần suất *(tham chiếu)* | 0.8559 ± 0.0094 | 0.348 ± 0.023 |
| 📏 Heuristic "đúng nhịp" | 0.6960 ± 0.0046 | −0.220 ± 0.038 |

| So sánh (ROC-AUC, ghép cặp trong từng fold) | LightGBM tốt hơn | Δ trung bình | Fold có CI 95% loại trừ 0 |
| :--- | :---: | :---: | :---: |
| LightGBM − Logistic Regression | 5 / 7 | +0.0009 | 0 / 7 |
| LightGBM − Quy tắc tần suất | **7 / 7** | +0.0163 | 7 / 7 |

> [!NOTE]
> - **Quy tắc tần suất** là một bảng tra đơn giản: tỷ lệ mua thực tế trên tập train của nhóm hộ có cùng số chuyến đi chợ trong 60 ngày. Chỉ riêng một tính năng này đã đạt ROC-AUC 0.856. **Toàn bộ phần học máy đa biến thêm khoảng +0.016 ROC-AUC.**
> - **LightGBM vs Logistic Regression**: với bộ 75 tính năng, hai mô hình gần như ngang nhau (+0.0009 ROC-AUC, Brier Skill Score 0.379 so với 0.378). Các tính năng mới (xác suất quay lại cá nhân, tỷ lệ tuần có đi chợ…) gói sẵn phần phi tuyến mà mô hình tuyến tính không tự học được.
> - Hiệu năng ổn định theo thời gian (độ lệch chuẩn ROC-AUC ≈ 0.01). Fold 592 và 648 khó hơn các fold còn lại ở mọi mô hình.
>
> Báo cáo đầy đủ theo từng fold: [`docs/reports/backtest_summary.md`](docs/reports/backtest_summary.md).

---

## ⏱️ 4c. Phân Tích Độ Nhạy: Cửa Sổ Dự Báo 7 Ngày vs 14 Ngày

Cùng pipeline, cùng mốc chốt, cùng 75 tính năng, chỉ đổi độ dài cửa sổ nhãn $\Delta t$. Đây là thí nghiệm, **mô hình chính vẫn dùng 14 ngày**.

| Chỉ số (LightGBM) | 14 ngày | 7 ngày |
| :--- | :---: | :---: |
| Tỷ lệ mua cơ sở (Test) | 68.8% | 54.8% |
| ROC-AUC tập Test [95% CI] | **0.866** [0.860; 0.871] | 0.835 [0.830; 0.841] |
| ROC-AUC backtest 7 mốc | **0.872** | 0.841 |
| Brier Skill Score backtest 7 mốc | **0.380** | 0.345 |
| Lift 10% đầu (% của mức tối đa lý thuyết) | 1.45× (99.5%) | 1.77× (97%) |
| Gains khi tiếp cận 30% đầu | 42.5% | 49.1% |

> [!NOTE]
> - **Cửa sổ 7 ngày khó dự báo hơn**: nhãn nhiễu hơn vì một hộ đi chợ đều đặn mỗi 7–10 ngày có thể mang nhãn 1 hay 0 chỉ do lệch mốc chốt vài ngày. ROC-AUC và Brier Skill Score đều thấp hơn rõ rệt (hai khoảng tin cậy không chồng nhau).
> - **Lift và Gains ở 7 ngày "đẹp hơn" chỉ vì tỷ lệ mua cơ sở thấp hơn** (trần lift tăng từ 1.45× lên 1.82×), không phải vì mô hình tốt hơn. Tính theo % của trần lý thuyết, mô hình 14 ngày còn sát trần hơn.
> - Nếu nghiệp vụ cần ra quyết định theo tuần, nên **huấn luyện mô hình 7 ngày riêng** để có xác suất đúng nghĩa.
>
> Tái hiện: `python -m src.experiments.horizon_sensitivity`.

---

## 🪟 4d. Thiết Kế Cửa Sổ Lấy Mẫu: Độ Dài Lịch Sử & Khoảng Cách Mốc Chốt

Thí nghiệm [`src/experiments/window_design.py`](src/experiments/window_design.py), LightGBM trên 27 tính năng lõi (Validation: trung bình 3 seed; backtest: trung bình 7 fold).

**Độ dài lịch sử dùng để tính tính năng** (mốc chốt giữ nguyên):

| Lịch sử | ROC-AUC Validation | ROC-AUC backtest |
| :--- | :---: | :---: |
| 90 ngày | 0.8687 | 0.8689 |
| 180 ngày (thiết kế cũ) | 0.8701 | 0.8704 |
| 365 ngày | 0.8707 | 0.8717 |
| **Toàn bộ lịch sử (đang dùng)** | 0.8702 | 0.8710 |

Lịch sử ngắn (90 ngày) kém rõ; từ 180 ngày trở lên các lựa chọn gần như ngang nhau. Dự án dùng **toàn bộ lịch sử** để không bỏ phí thông tin; các tính năng mang tên "N ngày" (ví dụ `spend_180d`) vẫn dùng đúng N ngày của chúng, chỉ các tính năng về thói quen dài hạn (chu kỳ đi chợ, cửa hàng chính, thâm niên) dùng toàn bộ lịch sử.

**Khoảng cách giữa các mốc chốt** (cùng khoảng ngày 200–494 cho train):

| Khoảng cách | Số mốc train | Số dòng train | ROC-AUC Validation | ROC-AUC backtest |
| :--- | :---: | :---: | :---: | :---: |
| 30 ngày (thiết kế cũ) | 10 | 25,000 | 0.8698 | 0.8709 |
| **14 ngày = cửa sổ nhãn (đang dùng)** | 22 | 55,000 | 0.8702 | 0.8710 |
| 7 ngày | 43 | 107,500 | 0.8704 | 0.8712 |

Ba lựa chọn cho kết quả gần như bằng nhau. **14 ngày được chọn vì lý do thiết kế**: các cửa sổ nhãn nối liền nhau, mỗi ngày làm nhãn đúng một lần. Với 30 ngày có 16 ngày giữa hai mốc không bao giờ được dùng làm nhãn; với 7 ngày nhãn của hai mốc liền nhau chồng 7 ngày.

---

## 📈 5. Bảng Phân Tầng 10 Phân Vị (Decile Lift Table, LightGBM)

Khi triển khai thực tế vào các chiến dịch Marketing / CRM, khách hàng được xếp hạng theo xác suất dự đoán từ cao xuống thấp và chia thành 10 phân vị (mỗi phân vị gồm 1,750 lượt quan sát hộ × mốc chốt):

| Nhóm Phân Vị (Decile) | Số Lượt | Khách Mua Thực Tế | Xác Suất Dự Báo TB | Tỷ Lệ Mua Thực Tế | Hệ Số Nâng (Lift) | Tỷ Lệ Tích Lũy (Gains) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Decile 1 (Cao nhất)** | 1,750 | 1,742 | **99.3%** | **99.5%** | **1.45x** | 14.5% |
| **Decile 2** | 1,750 | 1,715 | **97.9%** | **98.0%** | **1.42x** | 28.7% |
| **Decile 3** | 1,750 | 1,661 | **95.0%** | **94.9%** | **1.38x** | 42.5% |
| **Decile 4** | 1,750 | 1,563 | **90.2%** | **89.3%** | **1.30x** | 55.5% |
| **Decile 5** | 1,750 | 1,422 | **82.7%** | **81.3%** | **1.18x** | 67.3% |
| **Decile 6** | 1,750 | 1,235 | **72.4%** | **70.6%** | **1.03x** | 77.5% |
| **Decile 7** | 1,750 | 1,043 | **60.7%** | **59.6%** | **0.87x** | 86.2% |
| **Decile 8** | 1,750 | 851 | **49.3%** | **48.6%** | **0.71x** | 93.2% |
| **Decile 9** | 1,750 | 532 | **35.0%** | **30.4%** | **0.44x** | 97.7% |
| **Decile 10 (Thấp nhất)** | 1,750 | 282 | **15.9%** | **16.1%** | **0.23x** | 100.0% |

> [!TIP]
> **Ứng dụng thực tiễn (giả thuyết cần kiểm chứng)**:
> - Nhóm **Decile 1–3**: tỷ lệ mua tự nhiên **95%–100%**, nhiều khả năng không cần voucher (Organic Buyers).
> - Nhóm **Decile 6–8**: tỷ lệ mua **49%–71%**, là ứng viên cho nhóm "cần thuyết phục" (Persuadable).
>
> ⚠️ Mô hình propensity chỉ dự đoán *ai sẽ mua*, không đo *ai mua thêm nhờ được tác động*. Muốn khẳng định nhóm "Persuadable" cần mô hình **uplift** hoặc thí nghiệm A/B (xem mục Hạn chế).

---

## 🧠 6. Phân Tích Độ Quan Trọng Của Tính Năng & SHAP Explainability

| Hạng | Tên Tính Năng (Feature) | Độ Quan Trọng (Tree Gain) | Tác Động SHAP TB | Ý Nghĩa Kinh Doanh |
| :---: | :--- | :---: | :---: | :--- |
| **1** | `active_weeks_12w` | 115,669.5 | 0.3855 | Tỷ lệ tuần có đi chợ trong 12 tuần gần nhất |
| **2** | `baskets_count_60d` | 37,988.4 | 0.1676 | Số chuyến đi chợ trong 60 ngày |
| **3** | `personal_return_prob_14d` | 30,457.9 | 0.2687 | Xác suất quay lại trong 14 ngày, ước tính từ lịch sử của chính hộ |
| **4** | `shopping_days_28d` | 23,202.8 | 0.2993 | Số ngày có đi chợ trong 28 ngày |
| **5** | `days_since_last_basket` | 11,028.7 | 0.0677 | Số ngày kể từ chuyến gần nhất (Recency) |
| **6** | `hist_14d_hit_rate_8w` | 9,362.2 | 0.0644 | Tỷ lệ các cửa sổ 14 ngày trong 8 tuần qua có đi chợ |
| **7** | `baskets_count_30d` | 7,221.9 | 0.0709 | Số chuyến đi chợ trong 30 ngày |
| **8** | `baskets_count_90d` | 6,876.0 | – | Số chuyến đi chợ trong 90 ngày |
| **9** | `hist_14d_hit_rate_24w` | 5,761.7 | 0.0683 | Tỷ lệ các cửa sổ 14 ngày trong 24 tuần qua có đi chợ |
| **10** | `max_gap_90d` | 4,575.8 | 0.1179 | Khoảng nghỉ dài nhất giữa hai chuyến (90 ngày) |

*Nhóm "độ đều đặn hoạt động" chiếm **48%** tổng Tree Gain, 22 tính năng lõi còn lại 27%, "xác suất quay lại cá nhân" 11%. Mức thu nhập (`classification_3`) đứng thứ 5 theo SHAP (0.139). "–": ngoài top 10 SHAP.*

---

## 🧪 6b. Kho 104 Tính Năng, Ablation & Chọn Tính Năng

**Kho tính năng**: 27 tính năng lõi + 77 tính năng nghiên cứu chia thành 20 nhóm (6 nhóm từ insight EDA, 6 nhóm động lực thời gian, 8 nhóm mở rộng: lần mua cuối và tỷ trọng chi tiêu theo 8 ngành hàng, khoảng cách giữa các chuyến, xu hướng nhiều cửa sổ, cấu trúc giỏ, giờ đi chợ, mạng lưới cửa hàng, lịch sử chiến dịch). Tất cả là point-in-time, chỉ dùng dữ liệu $DAY \le t_0$, và qua test bất biến khi cắt dữ liệu sau $t_0$. **Mọi quyết định dựa trên tập Validation; tập Test không được dùng.**

**1. Ablation từng nhóm** (thêm một nhóm vào 27 tính năng lõi; LightGBM trung bình 3 seed, nhiễu ±0.0001):

| Nhóm tính năng | Δ Val ROC-AUC LightGBM | Δ Val ROC-AUC Logistic |
| :--- | :---: | :---: |
| **Độ đều đặn hoạt động** (số tuần có đi chợ / 12, số ngày đi chợ 28 ngày, khoảng nghỉ dài nhất…) | **+0.0007** | **+0.0013** |
| **Khoảng cách giữa các chuyến** | **+0.0007** | +0.0004 |
| **Tỷ lệ "trúng" 14 ngày trong quá khứ** | +0.0005 | **+0.0009** |
| **Xác suất quay lại cá nhân** (phân tích sống sót) | +0.0004 | **+0.0012** |
| 16 nhóm còn lại (độ rộng ngành hàng, xăng, coupon & chiến dịch, trưng bày, ngành hàng, giờ mua, cửa hàng…) | −0.0000 đến +0.0002 | −0.0002 đến +0.0002 |
| **Cả 104 tính năng** | **+0.0013** | **+0.0026** |

**2. Kiểm tra thống kê, không cần mô hình** ([`src/experiments/feature_screening.py`](src/experiments/feature_screening.py), chỉ tính trên Train, để báo cáo, không dùng để loại):
- Không có tính năng nào gần như hằng số (giá trị phổ biến nhất chiếm > 99%).
- 17 cặp gần trùng (|Spearman| > 0.95). 7 cặp mà bước chọn bằng mô hình loại cả hai đều là tính năng chiến dịch/coupon; 9 cặp được giữ cả hai là các biến tần suất (ví dụ số chuyến 60 và 90 ngày), vì cây quyết định dùng được chênh lệch giữa chúng.
- Xếp hạng theo mutual information với nhãn khớp vừa phải với xếp hạng Tree Gain (Spearman 0.57); 62/75 tính năng trùng nhau. Mutual information đánh giá từng tính năng riêng lẻ nên đánh giá cao cả các tính năng trùng thông tin; vì vậy quyết định cuối dựa trên mô hình.

**3. Chọn tính năng bằng mô hình** ([`src/experiments/feature_selection.py`](src/experiments/feature_selection.py)): huấn luyện LightGBM trên cả 104 tính năng, xếp hạng theo Tree Gain, so các bộ top-k trên Validation; song song thử chọn tham lam theo nhóm. Hình: `docs/reports/figures/35_feature_selection.png`.

| Bộ tính năng | Số tính năng | ROC-AUC Validation | ROC-AUC backtest | Brier Skill Score backtest |
| :--- | :---: | :---: | :---: | :---: |
| 27 lõi | 27 | 0.8702 | 0.8712 | 0.378 |
| Top 35 | 35 | 0.8715 | 0.8721 | 0.370 |
| **Top 75 (được chọn)** | **75** | **0.8716** | **0.8722** (tốt hơn 6/7 fold) | **0.3795** |
| Cả 104 | 104 | 0.8715 | – | – |
| Chọn tham lam theo nhóm | 37 | 0.8712 | – | – |

> [!IMPORTANT]
> **Kết luận:**
> - Mô hình chính dùng **75 tính năng** (22 lõi + 53 nghiên cứu, danh sách trong [`src/features/production.py`](src/features/production.py)): tốt nhất trên Validation và tốt hơn bộ lõi ở cả hai chỉ số trên backtest. Bộ 35 xếp hạng gần bằng nhưng xác suất kém chuẩn hơn cả bộ lõi, nên không dùng.
> - 29 tính năng bị loại phần lớn thuộc nhóm chiến dịch, coupon, xăng, giờ mua và nhân khẩu học: thông tin của chúng đã nằm trong các tính năng tần suất và độ đều đặn.
> - Mức cải thiện nhỏ (+0.001 ROC-AUC) và không fold nào có ý nghĩa riêng: dữ liệu giao dịch gần như đã được khai thác hết; thêm tính năng từ cùng nguồn dữ liệu khó tạo khác biệt lớn.
> - **Logistic Regression hưởng lợi nhiều hơn LightGBM** từ các tính năng thời gian (+0.0026 với cả 104 tính năng), vì chúng gói sẵn phần phi tuyến mà mô hình tuyến tính không tự học được.
>
> Báo cáo: [`docs/reports/feature_ablation.md`](docs/reports/feature_ablation.md), [`docs/reports/experiments/feature_screening.md`](docs/reports/experiments/feature_screening.md), [`docs/reports/experiments/feature_selection.md`](docs/reports/experiments/feature_selection.md), [`docs/reports/experiments/feature_selection_backtest.md`](docs/reports/experiments/feature_selection_backtest.md).

---

## 🚧 Hạn Chế Đã Biết & Hướng Phát Triển

1. **Propensity ≠ Uplift**: khuyến nghị "nhóm cần thuyết phục" mới là giả thuyết. Cần mô hình uplift dựa trên dữ liệu chiến dịch, và mô phỏng ROI phải tính trên lượt mua *tăng thêm*.
2. **Bootstrap theo dòng hơi lạc quan**: một hộ xuất hiện ở nhiều mốc chốt nên các dòng không hoàn toàn độc lập. Backtest 7 fold bổ sung góc nhìn biến động theo thời gian, nhưng chưa có bootstrap theo cụm hộ gia đình.
3. **Nhãn mục tiêu vẫn tính cả chuyến chỉ đổ xăng** là một lượt mua hợp lệ. Nếu bài toán kinh doanh chỉ quan tâm chuyến mua thực phẩm, cần định nghĩa lại $Y$ (loại giỏ KIOSK-GAS đơn thuần).
4. **Trần thông tin**: tinh chỉnh siêu tham số (30 cấu hình) và kho 104 tính năng chỉ cải thiện ROC-AUC khoảng +0.001. Muốn vượt trần cần **nguồn dữ liệu mới** (ví dụ dữ liệu ngoài siêu thị, sự kiện cá nhân), không phải thêm biến đổi từ cùng dữ liệu giao dịch.
5. **Logistic Regression chưa được tinh chỉnh** (C cố định 1.0), trong khi LightGBM đã được tinh chỉnh trên Validation.
6. **Chưa có pipeline chấm điểm (inference)** cho một mốc $t_0$ mới, chưa có giám sát drift.

---

## 🚀 7. Hướng Dẫn Cài Đặt & Tái Hiện Kết Quả (Reproduction Guide)

Dự án được xây dựng hoàn toàn khép kín trong môi trường ảo `.venv` của Python:

### Bước 1: Khởi tạo môi trường ảo và cài đặt thư viện
```bash
# Clone repository
git clone https://github.com/kien3007/purchasing-propensity-model.git
cd purchasing-propensity-model

# Tạo môi trường ảo Python 3.10
python -m venv .venv

# Kích hoạt môi trường (Windows PowerShell)
.\.venv\Scripts\Activate.ps1
# (Hoặc Linux/macOS: source .venv/bin/activate)

# Cài đặt package cùng dependencies (khai báo trong pyproject.toml)
pip install --upgrade pip
pip install -e ".[dev]"
```

### Bước 2: Chạy kiểm toán Unit Tests
```bash
# Unit tests (không cần dữ liệu gốc), chạy được ngay sau khi clone:
python -m pytest tests/ -v -m "not integration"
# Kết quả: 15 passed (nhãn mục tiêu, chống rò rỉ tương lai, chu kỳ & cửa sổ, tính năng mở rộng, baseline, thống kê, fold backtest)

# Toàn bộ test, gồm 5 integration tests (cần CSV gốc trong sample_data/ và model đã huấn luyện):
python -m pytest tests/ -v
# Kết quả: 20 passed, gồm test kiểm tra số liệu slide EDA và test bất biến: cả 104 tính năng tại t0 giống hệt khi cắt bỏ dữ liệu sau t0.
# Integration tests tự động skip nếu thiếu dữ liệu hoặc model.
```

### Bước 3: Chạy toàn bộ Pipeline Huấn Luyện & Xuất Báo Cáo
```bash
python -m src.pipelines.train_pipeline
```
```bash
# (Tùy chọn) Backtest cuốn chiếu 7 mốc thời gian (~1 phút):
python -m src.pipelines.backtest

# (Tùy chọn) Thí nghiệm ablation các nhóm tính năng mở rộng (~1 phút):
python -m src.pipelines.feature_ablation

# (Tùy chọn) Thí nghiệm bổ sung (kết quả ghi vào docs/reports/experiments/, mỗi lệnh vài phút đến ~20 phút):
python -m src.experiments.feature_screening
python -m src.experiments.feature_selection
python -m src.experiments.window_design
python -m src.experiments.hyperparameter_search
python -m src.experiments.feature_backtest
python -m src.experiments.horizon_sensitivity

# (Tùy chọn) Vẽ lại biểu đồ EDA và mô hình cho slide, rồi biên dịch deck (cần XeLaTeX):
python -m src.reporting.eda_deck_figures
python -m src.reporting.eda_figures
python -m src.reporting.model_figures
cd docs/presentation && xelatex presentation.tex && xelatex presentation.tex
```

*Pipeline sẽ tự động tải dữ liệu, xây dựng ma trận đặc trưng qua các mốc thời gian, dựng kho 104 tính năng, huấn luyện 3 mô hình (Heuristic, Logistic Regression và LightGBM trên 75 tính năng được chọn), xuất file mô hình `models/lightgbm_propensity_model.joblib` và cập nhật các file báo cáo trong `docs/reports/`.*

### Bước 4: Khám Phá Chuỗi 5 Jupyter Notebook Tương Tác
```bash
# Mở giao diện Jupyter Lab để khám phá trực quan từng giai đoạn:
jupyter lab notebooks/

# Hoặc thực thi lại toàn bộ chuỗi 5 notebooks:
jupyter nbconvert --to notebook --execute notebooks/01_eda_and_data_quality.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/02_point_in_time_feature_engineering.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/03_model_training_and_benchmarking.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/04_business_impact_and_decile_lift.ipynb --inplace
jupyter nbconvert --to notebook --execute notebooks/05_model_explainability_and_shap.ipynb --inplace
```

*Notebook 01 chỉ hiển thị biểu đồ, không ghi đè hình trong `docs/reports/figures/`; hình cho slide chỉ được tạo bởi các module trong `src/reporting/`.*

---

## ⚖️ Giấy Phép & Tác Quyền
Dự án được phát triển và công bố theo giấy phép MIT License. Toàn bộ mã nguồn mở phục vụ mục đích nghiên cứu, học tập và ứng dụng thực tiễn trong ngành khoa học dữ liệu bán lẻ.
