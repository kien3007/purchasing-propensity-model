# 🛒 Mô Hình Dự Đoán Xác Suất Mua Hàng Hộ Gia Đình (Household Purchase Propensity Model)
### Phân Tích Thực Nghiệm & Học Máy Trên Bộ Dữ Liệu Dunnhumby - The Complete Journey (2.6 Triệu Giao Dịch, 2,500 Hộ Gia Đình)

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: Passing](https://img.shields.io/badge/pytest-21%20passed-brightgreen.svg)]()
[![Model: LightGBM](https://img.shields.io/badge/Model-LightGBM%20GBDT-orange.svg)]()
[![ROC-AUC: 0.836](https://img.shields.io/badge/ROC--AUC-0.836-green.svg)]()
[![Brier Skill Score: 0.34](https://img.shields.io/badge/Brier%20Skill%20Score-0.34-blue.svg)]()

---

## 📌 1. Đặt Vấn Đề Kinh Doanh & Định Nghĩa Bài Toán

Trong ngành bán lẻ hiện đại (Supermarket & FMCG Retail), thấu hiểu và dự đoán chính xác khi nào khách hàng sẽ quay lại mua sắm là chìa khóa sống còn để:
- **Tối ưu hóa ngân sách tiếp thị (Marketing ROI)**: Tránh phát voucher cào bằng cho nhóm khách chắc chắn quay lại tự nhiên.
- **Kích hoạt đúng nhóm chuyển đổi (Persuadable Segment)**: Tập trung nguồn lực vào nhóm khách hàng đang lưỡng lự hoặc có dấu hiệu giãn cách chu kỳ mua.
- **Quản lý chuỗi cung ứng hàng tươi sống (Fresh Inventory Management)**: Dự báo sức mua ngắn hạn để giảm tỷ lệ hao hụt hàng cận hạn.

### 🎯 Phát biểu bài toán (Mathematical Formulation):
Dự đoán xác suất hộ gia đình $h \in \{1, 2, \dots, 2500\}$ sẽ phát sinh **ít nhất một lượt đi chợ/mua sắm hợp lệ ($> \$0$)** trong khoảng thời gian tương lai $\Delta t = 7$ ngày kể từ một mốc thời gian chốt sổ quan sát bất kỳ ($t_0$):

$$Y_{h, t_0} = \begin{cases} 1 & \text{nếu } \exists \text{ trip của hộ } h \text{ trong khoảng } (t_0, t_0 + 7] \\ 0 & \text{ngược lại} \end{cases}$$

### 🛡️ Ba Nguyên Tắc Thiết Kế Cốt Lõi:
1. **Cam kết 100% Số Liệu Thực Tế (Zero Hallucination)**: Toàn bộ số liệu, tỷ lệ phần trăm và thông số trong dự án đều được trích xuất và tính toán trực tiếp từ 2,595,732 dòng giao dịch thực tế của Dunnhumby.
2. **Kỷ Luật Point-in-Time Tuyệt Đối (Zero Future Leakage)**: Mọi biến số và tính năng (features) tại thời điểm $t_0$ chỉ được phép sử dụng dữ liệu phát sinh tính đến hết ngày $t_0$ ($DAY \le t_0$). Nghiêm cấm dùng Cross-Validation ngẫu nhiên trên toàn bộ tập dữ liệu (dễ gây rò rỉ thông tin tương lai).
3. **Diễn Giải Trực Quan Cho Cả Người Trong Ngành Lẫn Ngoài Ngành**: Mọi kết luận phân tích đều tuân thủ công thức 3 mảnh: **Hiện tượng đời thường + Con số neo thực tế + Hành động cụ thể**.

### 📋 Kết Quả Chính (Tóm Tắt)
- **Cửa sổ dự đoán 7 ngày**: tỷ lệ mua cơ sở 53%, gần mức 50/50 nên phân hóa khách rõ nhất và khớp nhịp ra quyết định chiến dịch hằng tuần.
- **LightGBM** đạt ROC-AUC **0.836** trên tập test ngoài thời gian (16 mốc, 40,000 lượt; Brier Skill Score 0.337) và **0.842 ± 0.009** trung bình qua backtest 7 mốc thời gian. Xác suất dự báo sát thực tế (ECE ≈ 0.7%).
- **Thang 6 mô hình, từ đơn giản đến phức tạp**: tỷ lệ chung (0.500) → lặp lại tuần trước (0.691) → quy tắc đúng nhịp (0.660) → tra bảng số chuyến 60 ngày (0.822) → Logistic Regression (0.834) → LightGBM (0.836). LightGBM tốt hơn mọi baseline có ý nghĩa thống kê trên tập test; trên backtest nó hơn các quy tắc ở 7/7 fold, còn hơn Logistic rất ít (+0.0015, 6/7 fold).
- **Thiết kế lấy mẫu**: các mốc chốt cách nhau **7 ngày, bằng đúng cửa sổ nhãn**, nên mọi ngày 201–711 được dùng làm nhãn đúng một lần (không chồng, không bỏ sót); tính năng dùng **toàn bộ lịch sử** trước mốc chốt.
- **Kho 200 tính năng → chọn 87 qua 4 bước**: lọc thống kê (200 → 155) → xếp hạng theo Tree Gain → chọn số lượng trên Validation (top 100) → bỏ tính năng có permutation importance không dương (→ 87). Bộ 87 tốt hơn 27 tính năng lõi ở cả 7/7 fold backtest (ROC-AUC 0.8416 so với 0.8395) và ngang cả kho 200 dù gọn hơn một nửa.
- **Tín hiệu mạnh nhất là nhịp đi chợ**: số chuyến có trọng số gần đây, tỷ lệ "trúng" 7 ngày trong 8 tuần qua, xác suất quay lại cá nhân và số ngày đi chợ trong 28 ngày dẫn đầu cả Tree Gain lẫn SHAP.
- **Tính đúng đắn được kiểm chứng**: mọi tính năng (cả 200) tại $t_0$ giống hệt khi cắt bỏ dữ liệu sau $t_0$; 21/21 test vượt qua.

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
│       ├── feature_ablation.md           # Ablation 37 nhóm tính năng nghiên cứu (+ feature_ablation.csv)
│       ├── backtest_comparisons.csv      # So sánh ghép cặp giữa các mô hình trên backtest (đầu vào hình 33)
│       ├── experiments/                  # Thí nghiệm: chọn tính năng 4 bước, độ dài lịch sử, khoảng cách mốc, siêu tham số
│       └── figures/                      # Biểu đồ: 21 hình EDA bởi eda_deck_figures.py; 13–18, 33–34 bởi model_figures.py
├── models/                      # Mô hình LightGBM đã huấn luyện (.joblib, git-ignored)
├── notebooks/                   # Chuỗi 5 Jupyter Notebooks tương tác hoàn chỉnh
│   ├── 01_eda_and_data_quality.ipynb             # Kiểm toán 8 bảng dữ liệu & phân tích chuyên sâu
│   ├── 02_point_in_time_feature_engineering.ipynb  # Kỷ luật Point-in-Time & trích xuất tính năng (minh họa nhóm lõi)
│   ├── 03_model_training_and_benchmarking.ipynb  # Benchmark thang baseline vs Logistic vs LightGBM
│   ├── 04_business_impact_and_decile_lift.ipynb  # Phân tầng 10 phân vị Decile Lift & ROI Marketing
│   └── 05_model_explainability_and_shap.ipynb    # Giải thích toàn cục qua Tree Gain, SHAP & Playbook CRM
├── sample_data/                 # Thư mục chứa 8 file CSV gốc từ Dunnhumby
├── src/                         # Gói mã nguồn Python chuẩn mực (Clean Architecture)
│   ├── config/settings.py       # Cấu hình cửa sổ thời gian, đường dẫn, siêu tham số
│   ├── data/loader.py           # Ingestion tối ưu RAM (downcasting) & tổng hợp giỏ hàng
│   ├── features/
│   │   ├── time_windows.py      # Sinh nhãn Point-in-Time trượt qua các mốc thời gian
│   │   ├── feature_builder.py   # 200 tính năng: 27 lõi + 173 nghiên cứu (37 nhóm, opt-in)
│   │   ├── labels.py            # Nhãn tiếng Việt cho cả 200 tính năng (hình, báo cáo, slide)
│   │   └── production.py        # 87 tính năng được chọn cho mô hình chính + bộ dựng kho tính năng
│   ├── models/
│   │   ├── baselines.py         # Thang baseline: tỷ lệ chung, lặp lại tuần trước, heuristic đúng nhịp, tra bảng tần suất, Logistic Regression
│   │   └── trainer.py           # LightGBM GBDT + Early Stopping + SHAP
│   ├── evaluation/
│   │   ├── metrics.py           # PR-AUC, ROC-AUC, Brier Score, ECE, Decile Lift Table
│   │   └── statistics.py        # Bootstrap CI & kiểm định bootstrap ghép cặp
│   ├── experiments/             # Thí nghiệm tái lập được (feature_screening, feature_selection, window_design, hyperparameter_search, feature_backtest)
│   ├── pipelines/
│   │   ├── train_pipeline.py    # Luồng huấn luyện, kiểm thử và xuất báo cáo tự động
│   │   ├── backtest.py          # Backtest cuốn chiếu 7 mốc thời gian
│   │   └── feature_ablation.py  # Thí nghiệm ablation 37 nhóm tính năng nghiên cứu
│   └── reporting/
│       ├── eda_stats.py         # Thống kê EDA tính trực tiếp từ dữ liệu (nguồn duy nhất cho số liệu trên slide)
│       ├── eda_deck_figures.py  # Vẽ lại 21 biểu đồ EDA dùng trong deck từ eda_stats
│       ├── eda_figures.py       # Vẽ lại 4 biểu đồ EDA đã hiệu đính (urgency dùng trong deck; tuần, đồ tươi, chiến dịch để tham khảo)
│       ├── model_figures.py     # Biểu đồ mô hình bản kỹ thuật (ROC + CI, backtest, ablation…) cho README/báo cáo
│       └── deck_figures.py      # Biểu đồ mô hình bản đơn giản cho deck (mỗi hình một ý, nhãn bằng lời thường)
├── tests/
│   └── test_data_quality.py     # 16 unit tests + 5 integration tests (chống rò rỉ, thống kê, data contracts, số liệu slide EDA)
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
1. **Căn cứ chọn cửa sổ 7 ngày**: Chu kỳ đi chợ có trung vị 2.0 ngày, trung bình 5.67 ngày; 82.0% chuyến đi kế tiếp diễn ra trong 7 ngày. Nhìn 7 ngày tới có 53.4% hộ quay lại (dao động chỉ ±0.66% giữa các mốc), gần mức 50/50 nên phân hóa khách rõ nhất; nhìn 14 ngày đã có 68.3% và 28 ngày 80.2%, phần lớn khách đều mang nhãn mua. 7 ngày cũng khớp nhịp ra quyết định chiến dịch hằng tuần.
2. **Phân phối giá trị giỏ hàng (Log-Normal)**: Đa số đi chợ hết \$17.18 (trung vị), nhưng các giỏ lớn kéo trung bình lên \$29.24. Phân phối lệch phải mạnh: mô hình cây (LightGBM) không bị ảnh hưởng, còn với mô hình tuyến tính nên cân nhắc biến đổi $\ln(1 + \text{Spend})$ để nén ngoại lai (hiện pipeline chỉ dùng chuẩn hóa Standard Scaler).
3. **Tương tác Độ trễ (Recency) & Tần suất (Frequency)**: Khách vừa đi chợ trong 3 ngày có xác suất quay lại trong 7 ngày 75.2%, nhưng vắng >30 ngày chỉ còn 14.2% (trung bình 5 mốc chốt). Tần suất chi phối mạnh hơn độ trễ: khách đi ≥16 lần/90 ngày dù vắng 15–30 ngày vẫn quay lại 62.2%, còn khách 1–5 lần vừa ghé 0–3 ngày chỉ 28.7%.
4. **Độ rộng ngành hàng & chi tiêu (Category Breadth & Spend)**: Trong cùng tầng tần suất vừa (6–15 giỏ/90 ngày), mua ≥11 ngành hàng có xác suất quay lại 60.2% so với 41.5% ở hộ mua 1–4 ngành; chi tiêu cũng cho mức chênh tương tự (41.4% → 63.2%). Ablation (mục 6b) cho thấy cả hai không thêm sức dự báo khi đã có các biến tần suất.
5. **Hàng tươi sống - Chỉ báo nhịp tiêu dùng**: *Định nghĩa* (dùng chung cho EDA và mô hình, xem `perishable_mask` trong `src/data/loader.py`): hàng hạn dùng vài ngày đến khoảng 2 tuần, gồm 7 nhóm: rau củ quả, thịt tươi, thịt đóng gói, hải sản, đồ nguội & quầy salad, bánh mì & bánh ngọt, và sữa/phô mai/sữa chua/bơ/trứng (tách từ ngành GROCERY vì dữ liệu không có ngành sữa riêng); đồ đông lạnh, đồ hộp, đồ khô không tính. Hàng tươi chiếm 34.8% doanh thu, có mặt trong 64.1% giỏ hàng. Khách vừa mua đồ tươi trong 3 ngày đạt 76.0% quay lại trong 7 ngày; tỷ lệ giảm dần còn 42.8% khi 15–30 ngày chưa mua, và 18.6% khi quá 30 ngày. Lưu ý: giỏ có đồ tươi thường là chuyến mua lớn nên lần đi chợ kế tiếp đến muộn hơn (trung vị 3 so với 2 ngày).
6. **Chiến dịch tiếp thị & Phiếu giảm giá**: Hộ đang có chiến dịch tại thời điểm quan sát có xác suất quay lại 72.0–82.5% (Loại A 72.0%, B 82.5%, C 82.3%), so với 44.4% khi không có. Đây là **tương quan, chưa phải nhân quả**: hộ được nhắm chiến dịch vốn đã đi chợ 151 lần trong 2 năm, so với 39 lần ở hộ không được nhắm. Tỷ lệ đổi phiếu của chiến dịch Loại A (16.0%) gấp đôi Loại B (7.9%) và Loại C (7.7%).
7. **Nhóm thông tin khuyết thiếu (UNKNOWN)**: 1,699 hộ không khai báo nhân khẩu học có tỷ lệ quay lại chỉ 41.9%, so với 77.7% ở nhóm khai báo, và đi chợ ít hơn hẳn (80 so với 175 chuyến). Dữ liệu khuyết **không** ngẫu nhiên. Vẫn giữ 100% mẫu với nhãn `UNKNOWN`: loại bỏ sẽ làm mô hình chỉ học hành vi của khách trung thành, và bản thân việc thiếu thông tin là một tín hiệu.
8. **Phân khúc khách hàng RFM** (R = số ngày từ lần mua cuối, F = số chuyến, M = tổng chi tiêu 2 năm; 6 nhóm theo quy tắc ngưỡng, xem `rfm_segments` trong `src/reporting/eda_stats.py`): 541 hộ VIP (trung vị R 2 ngày, F 199 chuyến, M \$6,926) gánh 54.3% doanh thu. 52 hộ "Nguy cơ rời bỏ" có F và M gần VIP (108 chuyến, \$4,041; tổng \$244K trong 2 năm) nhưng đã vắng trung vị 60 ngày: ưu tiên chiến dịch win-back (khoảng \$120K/năm nếu họ quay lại mức mua cũ).
9. **Mức độ tập trung doanh thu (Lorenz & Gini)**: Hệ số Gini = 0.5028. Cần tới 44% số hộ gia đình để tạo ra 80% doanh thu, chứng minh ngành hàng tiêu dùng thiết yếu không tuân theo quy luật Pareto 80/20 cực đoan.
10. **Tỷ trọng thâm nhập nhãn hàng riêng (Private Label)**: Nhãn hàng riêng chiếm 51.6% doanh số ngành bánh (PASTRY), nhưng mới đạt 5.0% ở quầy thịt tươi và 9.5% ở quầy mỹ phẩm/gia dụng (DRUG GM): dư địa để thử mở rộng nhãn riêng (dữ liệu không có giá vốn nên không định lượng được lợi nhuận).

### 🔬 6 Phát Hiện Chuyên Sâu Mới (Deep-Dive Insights):
1. **Kiểm toán chuỗi thời gian mở rộng mẫu (Panel Onboarding)**: 20 tuần đầu là giai đoạn tuyển mẫu: số hộ hoạt động trung bình 390 hộ/tuần (tuần 1–10) → 1,156 (tuần 11–20) → 1,322 (tuần 21–102); doanh thu tương ứng \$22.5K → \$69.0K → \$87.1K/tuần. Cần phân tích theo nhóm gia nhập (cohort) để tránh nhầm lẫn sự mở rộng mẫu với tăng trưởng thực tế của siêu thị.
2. **Nhịp mua đều đặn (Inter-purchase Regularity)**: Tại mốc Ngày 630, trong 2,434 hộ có ≥5 khoảng cách giữa các ngày đi chợ, nhóm đều đặn ($CV \le 0.65$) có xác suất quay lại 7 ngày **73.6%**, cao hơn **24.3 điểm %** so với nhóm thất thường ($CV > 0.85$, **49.3%**).
3. **Tách biệt giỏ xăng (KIOSK-GAS)**: Trong 22,056 giỏ hàng có xăng, có tới **95.8% (21,134 giỏ) chỉ mua xăng đơn thuần** với AOV \$24.82. Trong khi đó, giỏ thực phẩm 1 ngành hàng chỉ có AOV \$8.88. Việc tách riêng trạm xăng giúp định giá đúng giá trị thực của chuyến đi chợ.
4. **Cơ hội bán chéo sản phẩm vi mô (Cross-sell Affinities)**:
   - *Mì khô/Pasta $\to$ Sốt mì*: Xuất hiện trong 6,423 giỏ, tỷ lệ đính kèm đạt **45.8%** (gấp **10.8 lần** tỷ lệ nền 4.3%).
   - *Giấy vệ sinh $\to$ Khăn giấy cuộn*: Xuất hiện trong 3,743 giỏ, tỷ lệ đính kèm đạt **27.5%** (gấp **7.4 lần** tỷ lệ nền 3.7%).
   - *Phô mai $\to$ Thịt nguội*: Xuất hiện trong 11,420 giỏ, tỷ lệ đính kèm đạt **24.4%** (gấp **2.8 lần** tỷ lệ nền 8.6%).
5. **Cấu trúc chiết khấu niêm yết (Markdowns)**: Quầy tạp hóa chiếm số tiền giảm giá lớn nhất (\$817.5K / 58.5% của \$1.40M), nhưng thịt tươi, thịt đóng gói và hải sản đóng gói chịu mức giảm giá sâu nhất (**22.5% – 25.3%**); riêng hai ngành thịt đã tiêu tốn \$296K $\to$ Cần ưu tiên rà soát lại chính sách định giá và bảo quản hàng tươi sống.
6. **Hiệu ứng phiếu giảm giá trong cùng hộ gia đình (Within-Household Lift)**: So sánh trên 1,856 hộ có cả hai loại giao dịch, giá trị giỏ hàng trung bình (theo từng hộ) khi dùng coupon đạt **\$63.43**, gấp **2.04 lần** khi không dùng (**\$31.09**); 87.2% số hộ có giỏ coupon lớn hơn. Coupon gắn với giỏ lớn hơn ngay trong cùng một hộ, nên chênh lệch không chỉ do khách giàu dùng coupon nhiều hơn (dù vẫn là tương quan).

---

## 🔬 4. Kết Quả Kiểm Thử & So Sánh Benchmark (Out-of-Time Test Set)

**Quy trình**: dựng dữ liệu theo mốc chốt (bảng dưới) → xây kho 200 tính năng → chọn cấu hình LightGBM trên Validation (mục 4a) → chọn 87 tính năng qua 4 bước (mục 6b) → huấn luyện mô hình cuối trên 87 tính năng → so với thang 5 baseline trên Test và backtest (mục 4, 4b) → giải thích bằng SHAP (mục 6).

**Chia tập theo thời gian, trên một lưới mốc chốt cách nhau 7 ngày:**

| Tập | Mốc chốt $t_0$ | Số dòng | Tỷ lệ mua | Vai trò |
| :--- | :--- | :---: | :---: | :--- |
| Train | 200, 207, …, 494 (43 mốc) | 107,500 | 52.76% | Huấn luyện |
| Validation | 501, 508, …, 592 (14 mốc) | 35,000 | 53.66% | Early stopping, chọn siêu tham số, chọn tính năng |
| Test (OOT) | 599, 606, …, 704 (16 mốc) | 40,000 | 53.52% | Đánh giá cuối, chỉ dùng một lần |

- Mỗi dòng là một cặp (hộ, mốc chốt). Tính năng dùng **toàn bộ lịch sử** đến $t_0$; nhãn là có đi chợ trong $(t_0, t_0 + 7]$ hay không.
- Mốc cách nhau 7 ngày = độ dài cửa sổ nhãn: các cửa sổ nhãn nối liền nhau, **mọi ngày 201–711 làm nhãn đúng một lần**.
- Nhãn của tập trước kết thúc đúng vào mốc đầu tiên của tập sau (ví dụ mốc train cuối 494 → nhãn đến ngày 501 = mốc validation đầu). Tại mốc đó những ngày này đã là lịch sử, không bao giờ chạm vào nhãn của tập sau.

### Bảng So Sánh: Thang 5 Baseline và LightGBM

| Mô hình (đơn giản → phức tạp) | ROC-AUC [95% CI] | Brier Skill Score ↑ [95% CI] | Brier ↓ | Log Loss ↓ | ECE ↓ | PR-AUC | Top 20% Gains |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0. Tỷ lệ chung (mọi hộ cùng tỷ lệ mua trên train) | 0.5000 | 0.000 | 0.2488 | 0.691 | 0.0076 | 0.5352 | 20.3% |
| 1. Lặp lại tuần trước (có đi chợ trong 7 ngày qua) | 0.6911 [0.687, 0.696] | 0.146 [0.139, 0.153] | 0.2125 | 0.616 | 0.0053 | 0.6617 | 27.1% |
| 2. Heuristic "đúng nhịp" (urgency ≤ 1.2) | 0.6602 [0.655, 0.665] | −0.068 [−0.079, −0.056] | 0.2656 | 0.918 | 0.1855 | 0.6641 | 25.6% |
| 3. Tra bảng số chuyến 60 ngày | 0.8221 [0.818, 0.826] | 0.311 [0.303, 0.319] | 0.1715 | 0.514 | 0.0063 | 0.8356 | 34.1% |
| 4. Logistic Regression (87 tính năng, số + one-hot nhân khẩu) | 0.8337 [0.830, 0.838] | 0.332 [0.325, 0.341] | 0.1661 | 0.501 | 0.0067 | 0.8560 | 34.7% |
| 🌲 **LightGBM GBDT** (cây nông, 87 tính năng) | **0.8359** [0.832, 0.840] | **0.337** [0.329, 0.345] | **0.1649** | **0.497** | 0.0071 | **0.8585** | **34.8%** |

*Khoảng tin cậy 95% từ 1,000 lần bootstrap trên tập Test (40,000 lượt). LightGBM: `max_depth=3`, `num_leaves=8`, `min_child_samples=400`, `subsample=0.7`, `colsample_bytree=0.95`, `learning_rate=0.03`, early stopping (626 cây).*

**Kiểm định bootstrap ghép cặp** (hai mô hình được chấm trên cùng các mẫu bootstrap, nên nhiễu chung triệt tiêu):

| So sánh | Δ ROC-AUC [95% CI] | Δ Brier Skill Score [95% CI] |
| :--- | :---: | :---: |
| LightGBM − Logistic Regression | **+0.0022** [+0.0015, +0.0029] | **+0.0045** [+0.0030, +0.0061] |
| LightGBM − Tra bảng số chuyến 60 ngày | +0.0137 [+0.0122, +0.0155] | +0.026 [+0.023, +0.030] |
| LightGBM − Lặp lại tuần trước | +0.145 [+0.141, +0.149] | +0.191 [+0.184, +0.198] |
| LightGBM − Heuristic | +0.176 [+0.171, +0.181] | +0.405 [+0.393, +0.416] |

> [!IMPORTANT]
> **Đọc kết quả một cách trung thực:**
> - **Thang baseline cho thấy phần đóng góp của từng bước**: chỉ biết "tuần trước có đi chợ hay không" đã đạt ROC-AUC 0.69; biết số chuyến 60 ngày đạt 0.82; toàn bộ phần học máy đa biến thêm khoảng **+0.014** so với bảng tra này.
> - **Heuristic "đúng nhịp" kém cả "lặp lại tuần trước"** và có Brier Skill Score âm: quy tắc dùng ngưỡng cố định, không học từ dữ liệu, nên xác suất nó đưa ra không khớp thực tế (ECE 18.6%).
> - **PR-AUC không phải chỉ số chính**: với tỷ lệ mua cơ sở 53.5%, PR-AUC của một mô hình ngẫu nhiên đã ≈ 0.54, và Top Decile Lift tối đa về lý thuyết là $1/0.5352 \approx 1.87\times$. Dự án ưu tiên **ROC-AUC** và **Brier Skill Score** (mức cải thiện Brier so với việc luôn đoán tỷ lệ cơ sở).
> - **LightGBM tốt hơn Logistic Regression một cách nhỏ nhưng thật trên Test** (+0.0022 ROC-AUC, CI nằm hoàn toàn trên 0). Trên backtest (mục 4b) LightGBM thắng 6/7 fold nhưng chỉ 1 fold có ý nghĩa riêng: hai mô hình gần như ngang nhau.
> - **So sánh công bằng**: hai mô hình dùng cùng dữ liệu, cùng 87 tính năng. Logistic điền giá trị thiếu bằng trung vị, chuẩn hóa và one-hot nhân khẩu học; LightGBM dùng giá trị gốc và tự xử lý giá trị thiếu, biến phân loại. LightGBM dùng Validation để dừng sớm và đã được tinh chỉnh; Logistic dùng tham số mặc định (C = 1.0).

---

## 🔎 4a. Kiểm Toán Toàn Trình & Các Lỗi Đã Sửa

Toàn bộ quy trình được chạy lại từ đầu (xóa cache): kết quả **tái lập giống hệt đến từng chữ số**. Các số liệu EDA chính (275,542 giỏ; AOV \$29.24 / trung vị \$17.18; chu kỳ TB 5.67 ngày; 82.0% chuyến kế tiếp trong 7 ngày; Gini 0.5028; 44% hộ tạo 80% doanh thu) được tính lại độc lập và khớp. Kiểm toán phát hiện và sửa các lỗi sau:

| Vấn đề | Ảnh hưởng | Cách sửa |
| :--- | :--- | :--- |
| **50,257 giỏ thứ hai trong cùng ngày** tạo chu kỳ 0 ngày, nên `urgency_ratio` lên tới **17.9 triệu** | Méo heuristic và thang đo của Logistic Regression | Chu kỳ tính giữa các **ngày đi chợ phân biệt** (như EDA) |
| **Hộ không có lịch sử** (3.4% số dòng, tỷ lệ mua thật 8.5%) có `urgency` ≈ 1.0, bị chấm như "đúng nhịp" (57%) | Heuristic xếp hạng sai nhóm này | Hộ chưa có chu kỳ được so với chu kỳ trung vị toàn bộ hộ tại $t_0$ |
| Cửa sổ "30 ngày" thực tế phủ 31 ngày (`>=`), không thống nhất giữa các nhóm | Định nghĩa không chính xác | Mọi cửa sổ N ngày dùng $t_0 - N < DAY \le t_0$ |
| ECE bỏ sót dự báo đúng bằng 1.0 | Tiềm ẩn | Gán vào bin cuối |

**Tác động**: Heuristic ROC-AUC 0.606 → **0.644**, Brier Skill Score −0.400 → −0.249; ECE của LightGBM 2.4% → 2.1% (sau khi thống nhất định nghĩa đồ tươi sống: 2.3%). LightGBM/Logistic gần như không đổi về xếp hạng.

**Kiểm định chống rò rỉ mạnh nhất** (test tích hợp): tính toàn bộ 200 tính năng (lõi + nghiên cứu) tại $t_0 = 400$ từ dữ liệu đầy đủ và từ dữ liệu bị cắt tại $t_0$. Hai kết quả **giống hệt nhau**.

**Tinh chỉnh siêu tham số**: tìm ngẫu nhiên 30 cấu hình, chọn trên Validation. ROC-AUC Validation chỉ dao động 0.8400–0.8408 (trên 27 tính năng lõi; cấu hình cây nông đang dùng 0.8405, cấu hình mặc định cũ 0.8404), tức cấu hình mô hình không phải nút thắt. Trên backtest 7 fold, cấu hình cây nông có ROC-AUC gần như không đổi (0.8394 → 0.8392, tốt hơn ở 5/7 fold) nhưng **Brier Skill Score tốt hơn rõ** (0.309 → 0.338, 6/7 fold) và mô hình đơn giản hơn nhiều (độ sâu 3 thay vì 6). Chi tiết: [`docs/reports/experiments/`](docs/reports/experiments/) (`python -m src.experiments.hyperparameter_search`).

---

## 📆 4b. Backtest Cuốn Chiếu (Rolling-Origin, 7 Mốc Thời Gian)

Một tập test duy nhất chưa đủ để kết luận. Mỗi fold huấn luyện lại toàn bộ mô hình chỉ bằng dữ liệu quá khứ, trên cùng lưới 7 ngày: train ở các mốc 200, 207, …, T−14; early stopping ở T−7; test ở mốc T (T = 508, 536, …, 676). Fold có 107,500–167,500 dòng train.

| Mô hình | ROC-AUC (TB ± std, 7 fold) | Brier Skill Score (TB ± std) |
| :--- | :---: | :---: |
| 🌲 **LightGBM** (87 tính năng) | **0.8416 ± 0.0087** | **0.347 ± 0.019** |
| 📈 Logistic Regression (87 tính năng) | 0.8401 ± 0.0086 | 0.344 ± 0.017 |
| 🔢 Tra bảng số chuyến 60 ngày | 0.8263 ± 0.0087 | 0.318 ± 0.017 |
| 🔁 Lặp lại tuần trước | 0.6965 ± 0.0073 | 0.153 ± 0.012 |
| 📏 Heuristic "đúng nhịp" | 0.6603 ± 0.0058 | −0.070 ± 0.017 |
| ⚪ Tỷ lệ chung | 0.5000 | −0.001 ± 0.001 |

| So sánh (ROC-AUC, ghép cặp trong từng fold) | LightGBM tốt hơn | Δ trung bình | Fold có CI 95% loại trừ 0 |
| :--- | :---: | :---: | :---: |
| LightGBM − Logistic Regression | 6 / 7 | +0.0015 | 1 / 7 |
| LightGBM − Tra bảng số chuyến 60 ngày | **7 / 7** | +0.0153 | 7 / 7 |
| LightGBM − Lặp lại tuần trước | **7 / 7** | +0.1451 | 7 / 7 |
| LightGBM − Heuristic | **7 / 7** | +0.1813 | 7 / 7 |

> [!NOTE]
> - Thứ hạng của 6 mô hình giống hệt trên tập Test, và ổn định theo thời gian (độ lệch chuẩn ROC-AUC ≈ 0.009).
> - **LightGBM vs Logistic Regression**: với bộ 87 tính năng, hai mô hình gần như ngang nhau. Các tính năng thời gian (xác suất quay lại cá nhân, tỷ lệ "trúng" trong quá khứ…) gói sẵn phần phi tuyến mà mô hình tuyến tính không tự học được.
>
> Báo cáo đầy đủ theo từng fold: [`docs/reports/backtest_summary.md`](docs/reports/backtest_summary.md).

---

## 🪟 4c. Thiết Kế Cửa Sổ Lấy Mẫu: Độ Dài Lịch Sử & Khoảng Cách Mốc Chốt

Thí nghiệm [`src/experiments/window_design.py`](src/experiments/window_design.py), LightGBM trên 27 tính năng lõi (Validation: trung bình 3 seed; backtest: trung bình 7 fold).

**Độ dài lịch sử dùng để tính tính năng** (mốc chốt giữ nguyên):

| Lịch sử | ROC-AUC Validation | ROC-AUC backtest | Brier Skill Score backtest |
| :--- | :---: | :---: | :---: |
| 90 ngày | 0.8397 | 0.8384 | 0.340 |
| 180 ngày (thiết kế cũ) | 0.8407 | 0.8393 | 0.342 |
| 365 ngày | 0.8408 | 0.8399 | 0.341 |
| **Toàn bộ lịch sử (đang dùng)** | 0.8405 | 0.8395 | 0.336 |

Lịch sử ngắn (90 ngày) kém hơn; từ 180 ngày trở lên các lựa chọn gần như ngang nhau. Dự án dùng **toàn bộ lịch sử** để không bỏ phí thông tin; các tính năng mang tên "N ngày" (ví dụ `spend_180d`) vẫn dùng đúng N ngày của chúng, chỉ các tính năng về thói quen dài hạn (chu kỳ đi chợ, cửa hàng chính, thâm niên) dùng toàn bộ lịch sử.

**Khoảng cách giữa các mốc chốt** (cùng khoảng ngày 200–494 cho train):

| Khoảng cách | Số mốc train | Số dòng train | ROC-AUC Validation | ROC-AUC backtest |
| :--- | :---: | :---: | :---: | :---: |
| 30 ngày | 10 | 25,000 | 0.8389 | 0.8383 |
| 14 ngày | 22 | 55,000 | 0.8399 | 0.8391 |
| **7 ngày = cửa sổ nhãn (đang dùng)** | 43 | 107,500 | 0.8405 | 0.8395 |

Mốc càng dày càng tốt một chút, và **7 ngày còn là lựa chọn đúng về thiết kế**: các cửa sổ nhãn nối liền nhau, mỗi ngày làm nhãn đúng một lần. Với mốc thưa hơn cửa sổ nhãn (14 hay 30 ngày), có những ngày giữa hai mốc không bao giờ được dùng làm nhãn.

---

## 📈 5. Bảng Phân Tầng 10 Phân Vị (Decile Lift Table, LightGBM)

Khi triển khai thực tế vào các chiến dịch Marketing / CRM, khách hàng được xếp hạng theo xác suất dự đoán từ cao xuống thấp và chia thành 10 phân vị (mỗi phân vị gồm 4,000 lượt quan sát hộ × mốc chốt):

| Nhóm Phân Vị (Decile) | Số Lượt | Khách Mua Thực Tế | Xác Suất Dự Báo TB | Tỷ Lệ Mua Thực Tế | Hệ Số Nâng (Lift) | Tỷ Lệ Tích Lũy (Gains) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Decile 1 (Cao nhất)** | 4,000 | 3,875 | **96.5%** | **96.9%** | **1.81x** | 18.1% |
| **Decile 2** | 4,000 | 3,573 | **89.0%** | **89.3%** | **1.67x** | 34.8% |
| **Decile 3** | 4,000 | 3,217 | **80.5%** | **80.4%** | **1.50x** | 49.8% |
| **Decile 4** | 4,000 | 2,758 | **70.4%** | **69.0%** | **1.29x** | 62.7% |
| **Decile 5** | 4,000 | 2,348 | **59.6%** | **58.7%** | **1.10x** | 73.7% |
| **Decile 6** | 4,000 | 1,893 | **48.1%** | **47.3%** | **0.88x** | 82.5% |
| **Decile 7** | 4,000 | 1,503 | **37.9%** | **37.6%** | **0.70x** | 89.5% |
| **Decile 8** | 4,000 | 1,157 | **28.8%** | **28.9%** | **0.54x** | 94.9% |
| **Decile 9** | 4,000 | 728 | **19.1%** | **18.2%** | **0.34x** | 98.3% |
| **Decile 10 (Thấp nhất)** | 4,000 | 355 | **8.2%** | **8.9%** | **0.17x** | 100.0% |

> [!TIP]
> **Ứng dụng thực tiễn (giả thuyết cần kiểm chứng)**:
> - Nhóm **Decile 1–2**: tỷ lệ mua tự nhiên **89%–97%** trong 7 ngày, nhiều khả năng không cần voucher (Organic Buyers).
> - Nhóm **Decile 5–7**: tỷ lệ mua **38%–59%**, là ứng viên cho nhóm "cần thuyết phục" (Persuadable).
>
> ⚠️ Mô hình propensity chỉ dự đoán *ai sẽ mua*, không đo *ai mua thêm nhờ được tác động*. Muốn khẳng định nhóm "Persuadable" cần mô hình **uplift** hoặc thí nghiệm A/B (xem mục Hạn chế).

---

## 🧠 6. Phân Tích Độ Quan Trọng Của Tính Năng & SHAP Explainability

| Hạng | Tên Tính Năng (Feature) | Độ Quan Trọng (Tree Gain) | Mức Ảnh Hưởng (mean \|SHAP\|) | Ý Nghĩa Kinh Doanh |
| :---: | :--- | :---: | :---: | :--- |
| **1** | `decayed_trips_hl30` | 278,623.1 | 0.4411 | Số chuyến có trọng số gần đây: chuyến càng gần $t_0$ càng nặng (nửa trọng số sau 30 ngày) |
| **2** | `hist_hit_rate_8w` | 82,504.5 | 0.2246 | Tỷ lệ các cửa sổ 7 ngày trong 8 tuần qua có đi chợ |
| **3** | `personal_return_prob` | 42,475.0 | 0.2032 | Xác suất quay lại trong 7 ngày, ước tính từ lịch sử khoảng cách của chính hộ |
| **4** | `shopping_days_28d` | 32,877.2 | 0.1648 | Số ngày có đi chợ trong 28 ngày |
| **5** | `expected_days_to_next_trip` | 8,901.7 | 0.0584 | Số ngày dự kiến tới chuyến sau, theo các khoảng cách đã qua của hộ |
| **6** | `share_gaps_within_h_180d` | 7,975.6 | 0.0419 | Tỷ lệ khoảng cách giữa hai chuyến không quá 7 ngày (180 ngày) |
| **7** | `std_gap_90d` | 7,689.0 | 0.0461 | Độ dao động khoảng cách giữa các chuyến (90 ngày) |
| **8** | `category_days_30d_grocery_dry` | 7,480.4 | 0.0708 | Số ngày mua đồ khô, tạp hoá trong 30 ngày |
| **9** | `classification_3` | 5,694.2 | 0.0787 | Mức thu nhập |
| **10** | `max_gap_90d` | 4,206.4 | – | Khoảng nghỉ dài nhất giữa hai chuyến (90 ngày) |

*"–": ngoài 10 hạng đầu của xếp hạng ảnh hưởng (hạng 9 trong SHAP là `days_since_last_dairy_eggs`, 0.0419). `decayed_trips_hl30` gần như thay thế `baskets_count_60d` (Spearman 0.98): mô hình chọn bản có trọng số vì nó phân biệt được chuyến hôm qua và chuyến 50 ngày trước.*

---

## 🧪 6b. Kho 200 Tính Năng, Ablation & Chọn Tính Năng 4 Bước

**Kho tính năng**: 27 tính năng lõi + 173 tính năng nghiên cứu chia thành 37 nhóm: 6 nhóm từ insight EDA, 6 nhóm động lực thời gian, 8 nhóm mở rộng vòng 3 (lần mua cuối và tỷ trọng chi tiêu theo 8 ngành hàng, khoảng cách giữa các chuyến, xu hướng nhiều cửa sổ, cấu trúc giỏ, giờ đi chợ, mạng lưới cửa hàng, lịch sử chiến dịch) và 17 nhóm vòng 4 (96 tính năng: tần suất ở 7–365 ngày, hoạt động theo tuần và chuỗi tuần, số chuyến có trọng số gần đây, xu hướng theo tuần, tỷ số giữa các cửa sổ, phân phối khoảng cách, số ngày vắng so với nhịp quen, ngày quen trong tuần, giỏ gần nhất, số ngày mua theo nhóm hàng, ngành hàng mới, giảm giá và coupon dài hạn, loại chiến dịch đang nhận, cửa hàng khác và cửa hàng mới, chi tiêu trọn đời, tuần trong năm). Tất cả là point-in-time, chỉ dùng dữ liệu $DAY \le t_0$, và qua test bất biến khi cắt dữ liệu sau $t_0$. **Mọi quyết định dựa trên tập Train và Validation; tập Test không được dùng.**

**1. Ablation từng nhóm** (thêm một nhóm vào 27 tính năng lõi; LightGBM trung bình 3 seed, nhiễu ±0.0001):

| Nhóm tính năng | Δ Val ROC-AUC LightGBM | Δ Val ROC-AUC Logistic |
| :--- | :---: | :---: |
| **Phân phối khoảng cách** (vòng 4) | **+0.0010** | +0.0014 |
| **Số ngày vắng so với nhịp quen** (vòng 4) | **+0.0008** | **+0.0019** |
| **Khoảng cách giữa các chuyến** | **+0.0008** | +0.0007 |
| **Tần suất nhiều cửa sổ** / **Hoạt động theo tuần** (vòng 4) | +0.0006 | +0.0015 / **+0.0023** |
| **Độ đều đặn hoạt động** / **Tỷ lệ "trúng" trong quá khứ** | +0.0005 | +0.0017 / +0.0020 |
| 30 nhóm còn lại (giờ mua, cửa hàng, xăng, coupon & chiến dịch, giỏ hàng, ngành hàng…) | −0.0002 đến +0.0004 | −0.0003 đến +0.0019 |
| **Cả 200 tính năng** | **+0.0019** | **+0.0040** |

Mọi nhóm giúp rõ đều mô tả **nhịp đi chợ** của hộ. Nhóm "số chuyến có trọng số gần đây" thêm riêng vào bộ lõi không giúp gì (−0.0002) vì gần như trùng với số chuyến 60 ngày, dù sau đó nó đứng đầu Tree Gain khi thay thế biến kia.

**2. Chọn tính năng 4 bước** ([`src/experiments/feature_selection.py`](src/experiments/feature_selection.py); hình `docs/reports/figures/35_feature_selection.png`):

| Bước | Cách làm | Dữ liệu | Còn lại | ROC-AUC Validation |
| :--- | :--- | :--- | :---: | :---: |
| Kho ban đầu | 27 lõi + 173 nghiên cứu | – | 200 | 0.8424 |
| 1. Lọc thống kê | Bỏ tính năng gần như hằng số (> 99% một giá trị): 1. Với mỗi cặp gần trùng (\|Spearman\| > 0.95), giữ tính năng có mutual information với nhãn cao hơn: bỏ 44 | Train | 155 | 0.8423 |
| 2. Xếp hạng | LightGBM trên 155 tính năng, xếp theo Tree Gain (trung bình 3 seed) | Train + Val (dừng sớm) | – | – |
| 3. Chọn số lượng | So các bộ top-k, k = 10…150 (trung bình 3 seed): tốt nhất là top 100 | Validation | 100 | 0.8424 |
| 4. Tinh chỉnh | Permutation importance trên Validation: bỏ 13 tính năng xáo trộn mà điểm không giảm | Validation | **87** | **0.8426** |

**Xác nhận bằng backtest 7 fold** (mỗi fold học lại từ đầu):

| Bộ tính năng | ROC-AUC backtest | Brier Skill Score backtest |
| :--- | :---: | :---: |
| 27 lõi | 0.8395 | 0.337 |
| Cả 200 | 0.8415 (tốt hơn lõi 7/7 fold) | 0.347 |
| **87 được chọn** | **0.8416** (tốt hơn lõi 7/7 fold, 3/7 có ý nghĩa) | **0.347** |

> [!IMPORTANT]
> **Kết luận:**
> - Mô hình chính dùng **87 tính năng** (12 lõi + 75 nghiên cứu, danh sách trong [`src/features/production.py`](src/features/production.py)): tốt nhất trên Validation, tốt hơn bộ lõi ở cả 7/7 fold backtest và ngang cả kho 200 dù gọn hơn một nửa.
> - Các tính năng bị loại phần lớn thuộc nhóm chiến dịch, coupon, xăng, giờ mua, cửa hàng và các bản sao gần trùng của biến tần suất: thông tin của chúng đã nằm trong các tính năng nhịp đi chợ.
> - Mức cải thiện nhỏ (+0.002 ROC-AUC): kho 200 chỉ nhỉnh hơn kho 104 trước đó (+0.0003 trên backtest). Dữ liệu giao dịch gần như đã được khai thác hết; thêm tính năng từ cùng nguồn khó tạo khác biệt lớn.
> - **Logistic Regression hưởng lợi nhiều hơn LightGBM** từ các tính năng thời gian (+0.0040 với cả 200 tính năng), vì chúng gói sẵn phần phi tuyến mà mô hình tuyến tính không tự học được.
>
> Báo cáo: [`docs/reports/feature_ablation.md`](docs/reports/feature_ablation.md), [`docs/reports/experiments/feature_selection.md`](docs/reports/experiments/feature_selection.md), [`docs/reports/experiments/feature_selection_stages.csv`](docs/reports/experiments/feature_selection_stages.csv), [`docs/reports/experiments/feature_selection_backtest.md`](docs/reports/experiments/feature_selection_backtest.md), [`docs/reports/experiments/feature_screening.md`](docs/reports/experiments/feature_screening.md).

---

## 🚧 Hạn Chế Đã Biết & Hướng Phát Triển

1. **Propensity ≠ Uplift**: khuyến nghị "nhóm cần thuyết phục" mới là giả thuyết. Cần mô hình uplift dựa trên dữ liệu chiến dịch, và mô phỏng ROI phải tính trên lượt mua *tăng thêm*.
2. **Bootstrap theo dòng hơi lạc quan**: một hộ xuất hiện ở nhiều mốc chốt nên các dòng không hoàn toàn độc lập. Backtest 7 fold bổ sung góc nhìn biến động theo thời gian, nhưng chưa có bootstrap theo cụm hộ gia đình.
3. **Nhãn mục tiêu vẫn tính cả chuyến chỉ đổ xăng** là một lượt mua hợp lệ. Nếu bài toán kinh doanh chỉ quan tâm chuyến mua thực phẩm, cần định nghĩa lại $Y$ (loại giỏ KIOSK-GAS đơn thuần).
4. **Trần thông tin**: tinh chỉnh siêu tham số (30 cấu hình) và kho 200 tính năng chỉ cải thiện ROC-AUC khoảng +0.002. Muốn vượt trần cần **nguồn dữ liệu mới** (ví dụ dữ liệu ngoài siêu thị, sự kiện cá nhân), không phải thêm biến đổi từ cùng dữ liệu giao dịch.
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
# Kết quả: 16 passed (nhãn mục tiêu, chống rò rỉ tương lai, chu kỳ & cửa sổ, tính năng mở rộng, thang baseline, thống kê, fold backtest)

# Toàn bộ test, gồm 5 integration tests (cần CSV gốc trong sample_data/ và model đã huấn luyện):
python -m pytest tests/ -v
# Kết quả: 21 passed, gồm test kiểm tra số liệu slide EDA và test bất biến: cả 200 tính năng tại t0 giống hệt khi cắt bỏ dữ liệu sau t0.
# Integration tests tự động skip nếu thiếu dữ liệu hoặc model.
```

### Bước 3: Chạy toàn bộ Pipeline Huấn Luyện & Xuất Báo Cáo
```bash
python -m src.pipelines.train_pipeline
```
```bash
# (Tùy chọn) Backtest cuốn chiếu 7 mốc thời gian (~5 phút):
python -m src.pipelines.backtest

# (Tùy chọn) Thí nghiệm ablation 37 nhóm tính năng (~15 phút):
python -m src.pipelines.feature_ablation

# (Tùy chọn) Thí nghiệm bổ sung (kết quả ghi vào docs/reports/experiments/, mỗi lệnh vài phút đến ~20 phút):
python -m src.experiments.feature_screening
python -m src.experiments.feature_selection
python -m src.experiments.window_design
python -m src.experiments.hyperparameter_search
python -m src.experiments.feature_backtest

# (Tùy chọn) Vẽ lại biểu đồ EDA và mô hình cho slide, rồi biên dịch deck (cần XeLaTeX):
python -m src.reporting.eda_deck_figures
python -m src.reporting.eda_figures
python -m src.reporting.model_figures
python -m src.reporting.deck_figures
cd docs/presentation && xelatex presentation.tex && xelatex presentation.tex
```

*Pipeline sẽ tự động tải dữ liệu, xây dựng ma trận đặc trưng qua các mốc thời gian, dựng kho 200 tính năng, huấn luyện thang 6 mô hình (tỷ lệ chung, lặp lại tuần trước, heuristic, tra bảng tần suất, Logistic Regression và LightGBM trên 87 tính năng được chọn), xuất file mô hình `models/lightgbm_propensity_model.joblib` và cập nhật các file báo cáo trong `docs/reports/`.*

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
