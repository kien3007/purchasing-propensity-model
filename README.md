# 🛒 Mô Hình Dự Đoán Xác Suất Mua Hàng Hộ Gia Đình (Household Purchase Propensity Model)
### Phân Tích Thực Nghiệm & Học Máy Trên Bộ Dữ Liệu Dunnhumby - The Complete Journey (2.6 Triệu Giao Dịch, 2,500 Hộ Gia Đình)

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: Passing](https://img.shields.io/badge/pytest-19%20passed-brightgreen.svg)]()
[![Model: LightGBM](https://img.shields.io/badge/Model-LightGBM%20GBDT-orange.svg)]()
[![ROC-AUC: 0.861](https://img.shields.io/badge/ROC--AUC-0.861-green.svg)]()
[![Brier Skill Score: 0.35](https://img.shields.io/badge/Brier%20Skill%20Score-0.35-blue.svg)]()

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
- **LightGBM** đạt ROC-AUC **0.861** trên tập test ngoài thời gian (Brier Skill Score 0.351) và **0.867 ± 0.008** trung bình qua backtest 7 mốc thời gian. Xác suất dự báo sát thực tế (ECE ≈ 2%).
- **LightGBM thắng Logistic Regression ở 7/7 mốc**, nhưng mức chênh nhỏ (+0.004 ROC-AUC). Logistic vẫn là lựa chọn hợp lý nếu cần mô hình dễ giải thích.
- **Tần suất đi chợ là tín hiệu chính**: chỉ một bảng tra theo số chuyến trong 60 ngày đã đạt ROC-AUC 0.852; toàn bộ học máy đa biến thêm khoảng +0.015.
- **Mô hình đã chạm trần thông tin**: 27 tính năng nghiên cứu (6 nhóm từ EDA, 6 nhóm động lực thời gian) và 30 cấu hình siêu tham số đều chỉ thay đổi ROC-AUC ≤ 0.002.
- **Tính đúng đắn được kiểm chứng**: kết quả tái lập giống hệt khi chạy lại; mọi tính năng tại $t_0$ giống hệt khi cắt bỏ dữ liệu sau $t_0$; 18/18 test vượt qua.
- **Cửa sổ 14 ngày được giữ nguyên**: thử nghiệm cửa sổ 7 ngày cho dự báo kém hơn (ROC-AUC 0.836 so với 0.867 trên backtest).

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
│   │   ├── presentation.tex                    # Deck toàn trình (31 slide): 7 slide EDA lấy nguyên văn từ deck EDA đã duyệt → mô hình → backtest → ablation
│   │   └── presentation.pdf
│   └── reports/
│       ├── model_performance_summary.md  # Báo cáo hiệu năng mô hình (kèm bootstrap CI & kiểm định ghép cặp)
│       ├── model_performance_summary.json
│       ├── backtest_summary.md           # Backtest cuốn chiếu 7 mốc (+ backtest_folds.csv)
│       ├── feature_ablation.md           # Ablation 12 nhóm tính năng nghiên cứu (+ feature_ablation.csv)
│       ├── backtest_comparisons.csv      # So sánh ghép cặp giữa các mô hình trên backtest (đầu vào hình 33)
│       ├── experiments/                  # Kết quả thí nghiệm: tinh chỉnh siêu tham số, tính năng thời gian, cửa sổ 7 vs 14 ngày
│       └── figures/                      # Biểu đồ: 21 hình EDA bởi eda_deck_figures.py; 13–18, 33–34 bởi model_figures.py
├── models/                      # Mô hình LightGBM đã huấn luyện (.joblib, git-ignored)
├── notebooks/                   # Chuỗi 5 Jupyter Notebooks tương tác hoàn chỉnh
│   ├── 01_eda_and_data_quality.ipynb             # Kiểm toán 8 bảng dữ liệu & phân tích chuyên sâu
│   ├── 02_point_in_time_feature_engineering.ipynb  # Kỷ luật Point-in-Time & trích xuất 27 đặc trưng lõi
│   ├── 03_model_training_and_benchmarking.ipynb  # Benchmark Heuristic vs Logistic vs LightGBM
│   ├── 04_business_impact_and_decile_lift.ipynb  # Phân tầng 10 phân vị Decile Lift & ROI Marketing
│   └── 05_model_explainability_and_shap.ipynb    # Giải thích toàn cục qua Tree Gain, SHAP & Playbook CRM
├── sample_data/                 # Thư mục chứa 8 file CSV gốc từ Dunnhumby
├── src/                         # Gói mã nguồn Python chuẩn mực (Clean Architecture)
│   ├── config/settings.py       # Cấu hình cửa sổ thời gian, đường dẫn, siêu tham số
│   ├── data/loader.py           # Ingestion tối ưu RAM (downcasting) & tổng hợp giỏ hàng
│   ├── features/
│   │   ├── time_windows.py      # Sinh nhãn Point-in-Time trượt qua các mốc thời gian
│   │   └── feature_builder.py   # 27 tính năng lõi + 27 tính năng nghiên cứu (opt-in, phục vụ ablation)
│   ├── models/
│   │   ├── baselines.py         # Heuristic (Urgency Ratio), quy tắc tần suất & Logistic Regression (one-hot)
│   │   └── trainer.py           # LightGBM GBDT + Early Stopping + SHAP
│   ├── evaluation/
│   │   ├── metrics.py           # PR-AUC, ROC-AUC, Brier Score, ECE, Decile Lift Table
│   │   └── statistics.py        # Bootstrap CI & kiểm định bootstrap ghép cặp
│   ├── experiments/             # Thí nghiệm tái lập được (hyperparameter_search, feature_backtest, horizon_sensitivity)
│   ├── pipelines/
│   │   ├── train_pipeline.py    # Luồng huấn luyện, kiểm thử và xuất báo cáo tự động
│   │   ├── backtest.py          # Backtest cuốn chiếu 7 mốc thời gian
│   │   └── feature_ablation.py  # Thí nghiệm ablation 12 nhóm tính năng nghiên cứu
│   └── reporting/
│       ├── eda_stats.py         # Thống kê EDA tính trực tiếp từ dữ liệu (nguồn duy nhất cho số liệu trên slide)
│       ├── eda_deck_figures.py  # Vẽ lại 21 biểu đồ EDA dùng trong deck từ eda_stats
│       ├── eda_figures.py       # Vẽ lại 4 biểu đồ EDA đã hiệu đính (urgency dùng trong deck; tuần, đồ tươi, chiến dịch để tham khảo)
│       └── model_figures.py     # Vẽ lại các biểu đồ mô hình cho slide (ROC + CI, backtest, ablation…)
├── tests/
│   └── test_data_quality.py     # 14 unit tests + 5 integration tests (chống rò rỉ, thống kê, data contracts, số liệu slide EDA)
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
5. **Hàng tươi sống - Chỉ báo nhịp tiêu dùng**: Khách vừa mua đồ tươi trong 3 ngày đạt 90.0% quay lại; tỷ lệ giảm dần còn 69.5% khi 15–30 ngày chưa mua, và 37.7% khi quá 30 ngày. Lưu ý: giỏ có đồ tươi thường là chuyến mua lớn nên lần đi chợ kế tiếp đến muộn hơn (trung vị 3 so với 2 ngày).
6. **Chiến dịch tiếp thị & Phiếu giảm giá**: Hộ đang có chiến dịch tại thời điểm quan sát có xác suất quay lại 86.8–90.3% (Loại A/B/C), so với 59.9% khi không có. Đây là **tương quan, chưa phải nhân quả**: hộ được nhắm chiến dịch vốn đã đi chợ 151 lần trong 2 năm, so với 39 lần ở hộ không được nhắm. Tỷ lệ đổi phiếu của chiến dịch Loại A (16.0%) gấp đôi Loại B (7.9%) và Loại C (7.7%).
7. **Nhóm thông tin khuyết thiếu (UNKNOWN)**: 1,699 hộ không khai báo nhân khẩu học có tỷ lệ quay lại chỉ 57.7%, so với 90.9% ở nhóm khai báo, và đi chợ ít hơn hẳn (80 so với 175 chuyến). Dữ liệu khuyết **không** ngẫu nhiên. Vẫn giữ 100% mẫu với nhãn `UNKNOWN`: loại bỏ sẽ làm mô hình chỉ học hành vi của khách trung thành, và bản thân việc thiếu thông tin là một tín hiệu.
8. **Phân khúc khách hàng RFM**: 541 hộ VIP gánh 54.3% doanh thu siêu thị. Nhóm 52 hộ "Nguy cơ rời bỏ" (từng chi tiêu rất lớn nhưng đã vắng mặt gần 3 tháng) cần được kích hoạt chiến dịch win-back khẩn cấp để cứu vãn \$244K doanh thu.
9. **Mức độ tập trung doanh thu (Lorenz & Gini)**: Hệ số Gini = 0.5028. Cần tới 44% số hộ gia đình để tạo ra 80% doanh thu, chứng minh ngành hàng tiêu dùng thiết yếu không tuân theo quy luật Pareto 80/20 cực đoan.
10. **Tỷ trọng thâm nhập nhãn hàng riêng (Private Label)**: Nhãn hàng riêng chiếm 51.6% doanh số ngành bánh (PASTRY), nhưng mới đạt 5.0% ở quầy thịt tươi và 9.5% ở quầy mỹ phẩm/gia dụng (DRUG GM): dư địa để thử mở rộng nhãn riêng (dữ liệu không có giá vốn nên không định lượng được lợi nhuận).

### 🔬 6 Phát Hiện Chuyên Sâu Mới (Deep-Dive Insights):
1. **Kiểm toán chuỗi thời gian mở rộng mẫu (Panel Onboarding)**: 20 tuần đầu là giai đoạn tuyển mẫu: số hộ hoạt động trung bình 390 hộ/tuần (tuần 1–10) → 1,156 (tuần 11–20) → 1,322 (tuần 21–102); doanh thu tương ứng \$22.5K → \$69.0K → \$87.1K/tuần. Cần phân tích theo nhóm gia nhập (cohort) để tránh nhầm lẫn sự mở rộng mẫu với tăng trưởng thực tế của siêu thị.
2. **Nhịp mua đều đặn (Inter-purchase Regularity)**: Tại mốc Ngày 630, trong 2,434 hộ có ≥5 khoảng cách giữa các ngày đi chợ, nhóm đều đặn ($CV \le 0.65$) có xác suất quay lại 14 ngày **84.0%**, cao hơn **18.6 điểm %** so với nhóm thất thường ($CV > 0.85$, **65.4%**).
3. **Tách biệt giỏ xăng (KIOSK-GAS)**: Trong 22,056 giỏ hàng có xăng, có tới **95.8% (21,134 giỏ) chỉ mua xăng đơn thuần** với AOV \$24.82. Trong khi đó, giỏ thực phẩm 1 ngành hàng chỉ có AOV \$8.88. Việc tách riêng trạm xăng giúp định giá đúng giá trị thực của chuyến đi chợ.
4. **Cơ hội bán chéo sản phẩm vi mô (Cross-sell Affinities)**:
   - *Mì khô/Pasta $\to$ Sốt mì*: Xuất hiện trong 6,423 giỏ, tỷ lệ đính kèm đạt **45.8%** (gấp **10.8 lần** tỷ lệ nền 4.3%).
   - *Giấy vệ sinh $\to$ Khăn giấy cuộn*: Xuất hiện trong 3,743 giỏ, tỷ lệ đính kèm đạt **27.5%** (gấp **7.4 lần** tỷ lệ nền 3.7%).
   - *Phô mai $\to$ Thịt nguội*: Xuất hiện trong 11,420 giỏ, tỷ lệ đính kèm đạt **24.4%** (gấp **2.8 lần** tỷ lệ nền 8.6%).
5. **Cấu trúc chiết khấu niêm yết (Markdowns)**: Quầy tạp hóa chiếm số tiền giảm giá lớn nhất (\$817.5K / 58.5% của \$1.40M), nhưng thịt tươi, thịt đóng gói và hải sản đóng gói chịu mức giảm giá sâu nhất (**22.5% – 25.3%**); riêng hai ngành thịt đã tiêu tốn \$296K $\to$ Cần ưu tiên rà soát lại chính sách định giá và bảo quản hàng tươi sống.
6. **Hiệu ứng phiếu giảm giá trong cùng hộ gia đình (Within-Household Lift)**: So sánh trên 1,856 hộ có cả hai loại giao dịch, giá trị giỏ hàng trung bình (theo từng hộ) khi dùng coupon đạt **\$63.43**, gấp **2.04 lần** khi không dùng (**\$31.09**); 87.2% số hộ có giỏ coupon lớn hơn. Coupon gắn với giỏ lớn hơn ngay trong cùng một hộ, nên chênh lệch không chỉ do khách giàu dùng coupon nhiều hơn (dù vẫn là tương quan).

---

## 🔬 4. Kết Quả Kiểm Thử & So Sánh Benchmark (Out-of-Time Test Set)

**Chia tập theo thời gian (không chồng lấn cửa sổ nhãn):**

| Tập | Mốc chốt $t_0$ | Số dòng | Vai trò |
| :--- | :--- | :---: | :--- |
| Train | 200, 230, …, 500 (11 mốc) | 27,500 | Huấn luyện |
| Validation | 530, 560, 590 | 7,500 | Early stopping cho LightGBM |
| Test (OOT) | 650, 680 | 5,000 | Đánh giá cuối, tỷ lệ mua cơ sở = 70.14% |

### Bảng So Sánh Các Kiến Trúc Mô Hình:

| Kiến trúc mô hình | ROC-AUC [95% CI] | Brier Skill Score ↑ [95% CI] | Brier ↓ | Log Loss ↓ | ECE ↓ | PR-AUC | Top 20% Gains |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 🌲 **LightGBM GBDT** (cây nông) | **0.8607** [0.851, 0.871] | **0.351** [0.326, 0.376] | **0.1360** | **0.417** | **0.0208** | **0.9352** | **28.1%** |
| 📈 Logistic Regression (số + one-hot nhân khẩu) | 0.8545 [0.844, 0.865] | 0.336 [0.311, 0.362] | 0.1391 | 0.428 | 0.0225 | 0.9318 | 27.9% |
| 📏 Heuristic "đúng nhịp" (urgency ≤ 1.2) | 0.6441 [0.625, 0.662] | −0.249 [−0.298, −0.203] | 0.2616 | 0.960 | 0.1965 | 0.7931 | 22.3% |

*Khoảng tin cậy 95% từ 1,000 lần bootstrap trên tập Test. Mô hình dùng 27 tính năng lõi. LightGBM: `max_depth=3`, `num_leaves=8`, `min_child_samples=400`, `subsample=0.7`, `colsample_bytree=0.95`, `learning_rate=0.03`, early stopping.*

**Kiểm định bootstrap ghép cặp** (hai mô hình được chấm trên cùng các mẫu bootstrap, nên nhiễu chung triệt tiêu):

| So sánh | Δ ROC-AUC [95% CI] | Δ Brier Skill Score [95% CI] |
| :--- | :---: | :---: |
| LightGBM − Logistic Regression | **+0.0062** [+0.0038, +0.0088] | **+0.015** [+0.009, +0.020] |
| LightGBM − Heuristic | +0.217 [+0.199, +0.236] | +0.599 [+0.552, +0.647] |

> [!IMPORTANT]
> **Đọc kết quả một cách trung thực:**
> - **PR-AUC không phải chỉ số chính**: với tỷ lệ mua cơ sở 70%, PR-AUC của một mô hình ngẫu nhiên đã ≈ 0.70, và Top Decile Lift tối đa về lý thuyết chỉ là $1/0.7014 \approx 1.43\times$. Vì vậy dự án ưu tiên **ROC-AUC** và **Brier Skill Score** (mức cải thiện Brier so với việc luôn đoán tỷ lệ cơ sở).
> - **LightGBM tốt hơn Logistic Regression một cách nhỏ nhưng thật**: khoảng tin cậy riêng của hai mô hình chồng nhau, nhưng kiểm định ghép cặp cho thấy chênh lệch +0.0062 ROC-AUC nằm hoàn toàn trên 0. Backtest 7 mốc (mục 4b) xác nhận LightGBM thắng ở **cả 7/7 fold** (5/7 có ý nghĩa thống kê).
> - **So sánh công bằng**: Logistic Regression được dùng cả nhân khẩu học (one-hot). `primary_store_id` đã bị loại khỏi mô hình vì mã cửa hàng không có thứ tự số; trên Validation, loại bỏ không làm giảm hiệu năng, còn mã hóa thành biến phân loại 228 mức thì bị overfit.
> - **Xác suất đầu ra đã sát thực tế** (ECE ≈ 2%). Đã thử thêm hiệu chuẩn Isotonic: không cải thiện đáng kể, nên đã loại bỏ.

---

## 🔎 4a. Kiểm Toán Toàn Trình & Các Lỗi Đã Sửa

Toàn bộ quy trình được chạy lại từ đầu (xóa cache): kết quả **tái lập giống hệt đến từng chữ số**. Các số liệu EDA chính (275,542 giỏ; AOV \$29.24 / trung vị \$17.18; chu kỳ TB 5.67 ngày; 82.0% / 92.4% quay lại trong 7 / 14 ngày; Gini 0.5028; 44% hộ tạo 80% doanh thu) được tính lại độc lập và khớp. Kiểm toán phát hiện và sửa các lỗi sau:

| Vấn đề | Ảnh hưởng | Cách sửa |
| :--- | :--- | :--- |
| **50,257 giỏ thứ hai trong cùng ngày** tạo chu kỳ 0 ngày, nên `urgency_ratio` lên tới **17.9 triệu** | Méo heuristic và thang đo của Logistic Regression | Chu kỳ tính giữa các **ngày đi chợ phân biệt** (như EDA) |
| **Hộ không có lịch sử** (3.4% số dòng, tỷ lệ mua thật 8.5%) có `urgency` ≈ 1.0, bị chấm như "đúng nhịp" (57%) | Heuristic xếp hạng sai nhóm này | Hộ chưa có chu kỳ được so với chu kỳ trung vị toàn bộ hộ tại $t_0$ |
| Cửa sổ "30 ngày" thực tế phủ 31 ngày (`>=`), không thống nhất giữa các nhóm | Định nghĩa không chính xác | Mọi cửa sổ N ngày dùng $t_0 - N < DAY \le t_0$ |
| ECE bỏ sót dự báo đúng bằng 1.0 | Tiềm ẩn | Gán vào bin cuối |

**Tác động**: Heuristic ROC-AUC 0.606 → **0.644**, Brier Skill Score −0.400 → −0.249; ECE của LightGBM 2.4% → 2.1%. LightGBM/Logistic gần như không đổi về xếp hạng.

**Kiểm định chống rò rỉ mạnh nhất** (test tích hợp mới): tính toàn bộ 54 tính năng (lõi + nghiên cứu) tại $t_0 = 400$ từ dữ liệu đầy đủ và từ dữ liệu bị cắt tại $t_0$. Hai kết quả **giống hệt nhau**.

**Tinh chỉnh siêu tham số**: tìm ngẫu nhiên 30 cấu hình, chọn trên Validation. ROC-AUC Validation chỉ dao động 0.8694–0.8715, tức mô hình đã chạm trần thông tin. Cấu hình cây nông được chọn có ROC-AUC không đổi trên backtest (+0.0003, 4/7 fold) nhưng **Brier Skill Score tốt hơn** (0.360 → 0.367, 6/7 fold) và mô hình đơn giản hơn nhiều (độ sâu 3 thay vì 6). Chi tiết: [`docs/reports/experiments/`](docs/reports/experiments/) (`python -m src.experiments.hyperparameter_search`).

---

## 📆 4b. Backtest Cuốn Chiếu (Rolling-Origin, 7 Mốc Thời Gian)

Một tập test duy nhất chưa đủ để kết luận. Mỗi fold huấn luyện lại toàn bộ mô hình chỉ bằng dữ liệu quá khứ: train ở các mốc 200…T−60, early stopping ở T−30, test ở mốc T. Mọi cửa sổ nhãn train/val đều kết thúc trước T. Fold có 22,500–37,500 dòng train.

| Mô hình | ROC-AUC (TB ± std, 7 fold) | Brier Skill Score (TB ± std) |
| :--- | :---: | :---: |
| 🌲 **LightGBM** | **0.8669 ± 0.0083** | **0.367 ± 0.021** |
| 📈 Logistic Regression | 0.8631 ± 0.0092 | 0.359 ± 0.023 |
| 🔢 Quy tắc tần suất *(tham chiếu)* | 0.8521 ± 0.0057 | 0.340 ± 0.014 |
| 📏 Heuristic "đúng nhịp" | 0.6444 ± 0.0064 | −0.237 ± 0.025 |

| So sánh (ROC-AUC, ghép cặp trong từng fold) | LightGBM tốt hơn | Δ trung bình | Fold có CI 95% loại trừ 0 |
| :--- | :---: | :---: | :---: |
| LightGBM − Logistic Regression | **7 / 7** | +0.0038 | 5 / 7 |
| LightGBM − Quy tắc tần suất | **7 / 7** | +0.0149 | 7 / 7 |

> [!NOTE]
> - **Quy tắc tần suất** là một bảng tra đơn giản: tỷ lệ mua thực tế trên tập train của nhóm hộ có cùng số chuyến đi chợ trong 60 ngày. Chỉ riêng một tính năng này đã đạt ROC-AUC 0.852. **Toàn bộ phần học máy đa biến chỉ thêm được khoảng +0.015 ROC-AUC**, vì phần lớn tín hiệu dự báo nằm ở tần suất đi chợ.
> - **LightGBM vs Logistic Regression**: thắng 7/7 fold (kiểm định dấu, p ≈ 0.016 hai phía), có ý nghĩa ở 5/7 fold, nhưng mức chênh nhỏ (+0.0038 ROC-AUC, +0.008 BSS). Logistic Regression đơn giản, dễ giải thích hơn và vẫn là một lựa chọn triển khai hợp lý.
> - Hiệu năng ổn định theo thời gian (độ lệch chuẩn ROC-AUC < 0.01). Không thấy dấu hiệu suy giảm khi đi về cuối dữ liệu.
>
> Báo cáo đầy đủ theo từng fold: [`docs/reports/backtest_summary.md`](docs/reports/backtest_summary.md).

---

## ⏱️ 4c. Phân Tích Độ Nhạy: Cửa Sổ Dự Báo 7 Ngày vs 14 Ngày

Cùng pipeline, cùng mốc chốt, chỉ đổi độ dài cửa sổ nhãn $\Delta t$. Đây là thí nghiệm, **mô hình chính vẫn dùng 14 ngày**.

| Chỉ số (LightGBM) | 14 ngày | 7 ngày |
| :--- | :---: | :---: |
| Tỷ lệ mua cơ sở | 70.1% | 54.2% |
| ROC-AUC tập Test [95% CI] | **0.861** [0.851; 0.870] | 0.834 [0.823; 0.844] |
| ROC-AUC backtest 7 mốc | **0.867** | 0.836 |
| Brier Skill Score backtest 7 mốc | **0.367** | 0.335 |
| Lift 10% đầu (% của mức tối đa lý thuyết) | 1.41× (99%) | 1.79× (97%) |
| Gains khi tiếp cận 30% đầu | 41.5% | 49.4% |

> [!NOTE]
> - **Cửa sổ 7 ngày khó dự báo hơn**: nhãn nhiễu hơn vì một hộ đi chợ đều đặn mỗi 7–10 ngày có thể mang nhãn 1 hay 0 chỉ do lệch mốc chốt vài ngày. ROC-AUC và Brier Skill Score đều thấp hơn rõ rệt (hai khoảng tin cậy không chồng nhau).
> - **Lift và Gains ở 7 ngày "đẹp hơn" chỉ vì tỷ lệ mua cơ sở thấp hơn** (trần lift tăng từ 1.43× lên 1.85×), không phải vì mô hình tốt hơn. Tính theo % của trần lý thuyết, mô hình 14 ngày còn sát trần hơn.
> - **Đặc trưng ngày trong tuần không giúp được** ở cả hai cửa sổ: cửa sổ 7 hay 14 ngày luôn chứa đủ mọi thứ trong tuần.
> - Nếu nghiệp vụ cần ra quyết định theo tuần, nên **huấn luyện mô hình 7 ngày riêng** (để có xác suất đúng; dùng lại điểm của mô hình 14 ngày chỉ cho Brier Skill Score 0.22) và bật 2 nhóm tính năng thời gian (xác suất quay lại cá nhân, tỷ lệ trúng quá khứ), vốn hữu ích hơn ở cửa sổ ngắn.
>
> Tái hiện: đặt `prediction_window_days = 7` trong [`src/config/settings.py`](src/config/settings.py) rồi chạy lại pipeline và backtest.

---

## 📈 5. Bảng Phân Tầng 10 Phân Vị (Decile Lift Table, LightGBM)

Khi triển khai thực tế vào các chiến dịch Marketing / CRM, khách hàng được xếp hạng theo xác suất dự đoán từ cao xuống thấp và chia thành 10 phân vị (mỗi phân vị gồm 500 lượt quan sát hộ × mốc chốt):

| Nhóm Phân Vị (Decile) | Số Lượt | Khách Mua Thực Tế | Xác Suất Dự Báo TB | Tỷ Lệ Mua Thực Tế | Hệ Số Nâng (Lift) | Tỷ Lệ Tích Lũy (Gains) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Decile 1 (Cao nhất)** | 500 | 495 | **99.3%** | **99.0%** | **1.41x** | 14.1% |
| **Decile 2** | 500 | 490 | **97.6%** | **98.0%** | **1.40x** | 28.1% |
| **Decile 3** | 500 | 472 | **94.4%** | **94.4%** | **1.35x** | 41.5% |
| **Decile 4** | 500 | 456 | **89.4%** | **91.2%** | **1.30x** | 54.5% |
| **Decile 5** | 500 | 423 | **82.0%** | **84.6%** | **1.21x** | 66.6% |
| **Decile 6** | 500 | 343 | **70.9%** | **68.6%** | **0.98x** | 76.4% |
| **Decile 7** | 500 | 317 | **58.3%** | **63.4%** | **0.90x** | 85.4% |
| **Decile 8** | 500 | 252 | **46.7%** | **50.4%** | **0.72x** | 92.6% |
| **Decile 9** | 500 | 172 | **32.2%** | **34.4%** | **0.49x** | 97.5% |
| **Decile 10 (Thấp nhất)** | 500 | 87 | **15.1%** | **17.4%** | **0.25x** | 100.0% |

> [!TIP]
> **Ứng dụng thực tiễn (giả thuyết cần kiểm chứng)**:
> - Nhóm **Decile 1–3**: tỷ lệ mua tự nhiên **94%–99%**, nhiều khả năng không cần voucher (Organic Buyers).
> - Nhóm **Decile 6–8**: tỷ lệ mua **50%–69%**, là ứng viên cho nhóm "cần thuyết phục" (Persuadable).
>
> ⚠️ Mô hình propensity chỉ dự đoán *ai sẽ mua*, không đo *ai mua thêm nhờ được tác động*. Muốn khẳng định nhóm "Persuadable" cần mô hình **uplift** hoặc thí nghiệm A/B (xem mục Hạn chế).

---

## 🧠 6. Phân Tích Độ Quan Trọng Của Tính Năng & SHAP Explainability

| Hạng | Tên Tính Năng (Feature) | Độ Quan Trọng (Tree Gain) | Tác Động SHAP TB | Ý Nghĩa Kinh Doanh |
| :---: | :--- | :---: | :---: | :--- |
| **1** | `baskets_count_60d` | 50,010.1 | 0.3719 | Tần suất mua hàng trung hạn (60 ngày), thước đo nhịp sống cốt lõi |
| **2** | `baskets_count_90d` | 38,134.4 | 0.2913 | Độ ổn định mua sắm dài hạn trong quý |
| **3** | `baskets_count_30d` | 12,170.3 | 0.2674 | Tần suất mua sắm trong tháng vừa qua |
| **4** | `baskets_count_180d` | 11,305.0 | 0.2114 | Tần suất mua sắm nửa năm |
| **5** | `days_since_last_basket` | 7,620.7 | 0.1060 | Số ngày kể từ giỏ hàng gần nhất (Recency kinh điển) |
| **6** | `spend_30d` | 6,819.1 | 0.1999 | Tổng ngân sách chi tiêu gần nhất |
| **7** | `std_inter_trip` | 5,509.8 | 0.2077 | Độ biến động chu kỳ đi chợ (đi đều đặn vs thất thường) |
| **8** | `urgency_ratio` | 2,943.2 | 0.0907 | Tỷ lệ quá hạn chu kỳ cá nhân hóa (Recency / Chu kỳ trung vị) |
| **9** | `days_since_last_perishable` | 2,159.4 | 0.0778 | Số ngày kể từ lần mua đồ tươi sống cuối |
| **10** | `baskets_count_14d` | 1,912.4 | 0.0938 | Tần suất mua sắm 2 tuần gần nhất |

*5 biến đếm số chuyến chiếm **76.5%** tổng Tree Gain.*

---

## 🧪 6b. Thí Nghiệm Ablation: Tìm Kiếm Tính Năng Mới

27 tính năng nghiên cứu (point-in-time, chỉ dùng dữ liệu $DAY \le t_0$), chia thành 12 nhóm, được thêm lần lượt vào 27 tính năng lõi. **Quyết định dựa trên tập Validation; tập Test và backtest chỉ để xác nhận.** LightGBM lấy trung bình 3 seed (nhiễu ±0.0001).

| Nhóm tính năng | Căn cứ | Δ Val ROC-AUC LightGBM | Δ Val ROC-AUC Logistic |
| :--- | :--- | :---: | :---: |
| Độ rộng ngành hàng | EDA: 65.4% → 84.3% khi mua nhiều ngành (cùng tầng tần suất) | −0.0001 | +0.0001 |
| Giỏ chỉ đổ xăng | EDA: 95.8% giỏ có xăng chỉ mua xăng | −0.0000 | −0.0001 |
| Nhịp đều đặn (CV) | EDA: CV ≤ 0.65: 84.0% vs CV > 0.85: 65.4% | −0.0003 | −0.0001 |
| Nhãn riêng / đồ tươi | EDA: cơ cấu giỏ | −0.0001 | +0.0001 |
| Coupon & chiến dịch | EDA: 86.8–90.3% vs 59.9% (tương quan) | +0.0001 | −0.0006 |
| Trưng bày / tờ rơi (`causal_data`, 36.8M dòng) | EDA | −0.0001 | +0.0000 |
| **Xác suất quay lại cá nhân** | Phân tích sống sót: $P(\text{quay lại trong 14 ngày} \mid \text{đã vắng } e \text{ ngày})$ từ lịch sử của chính hộ, co về mức toàn bộ hộ | +0.0001 | **+0.0014** |
| **Tỷ lệ "trúng" 14 ngày trong quá khứ** | Nhãn đo trên 24 cửa sổ đã kết thúc trước $t_0$ | −0.0002 | **+0.0010** |
| Độ đều đặn hoạt động | Số tuần hoạt động/12, khoảng nghỉ dài nhất… | −0.0009 | +0.0008 |
| Thâm niên khách hàng | Ngày từ lần mua đầu, chuyến/tuần trọn đời | +0.0001 | −0.0004 |
| Xu hướng chi tiêu | Chi tiêu 30/90 ngày, tỷ lệ giảm giá | −0.0002 | +0.0002 |
| Ngày lễ trong cửa sổ | Thanksgiving, Giáng sinh (lịch biết trước) | −0.0001 | +0.0000 |

> [!IMPORTANT]
> **Kết luận:**
> - **LightGBM không hưởng lợi từ nhóm nào**: mọi thay đổi ≤ 0.0009. Mô hình cây đã tự học được quan hệ phi tuyến giữa độ trễ, tần suất và khả năng quay lại.
> - **Logistic Regression hưởng lợi từ 2 nhóm tính năng thời gian**: "xác suất quay lại cá nhân" và "tỷ lệ trúng quá khứ" gói sẵn phần phi tuyến mà mô hình tuyến tính không tự học được. Backtest 7 fold xác nhận: Logistic **+0.0026 ROC-AUC, tốt hơn ở 7/7 fold**, thu hẹp khoảng cách với LightGBM còn ~0.001. Các nhóm này chưa được đưa vào mô hình chính vì không giúp LightGBM (mô hình sản phẩm).
> - **Insight EDA không sai**: chúng là hiệu ứng **đơn biến**, nhưng thông tin của chúng đã nằm sẵn trong các tính năng tần suất/recency (ví dụ `dept_breadth_90d` tương quan Spearman **0.79** với `baskets_count_60d`). Chúng vẫn có giá trị **kinh doanh** (cross-sell, định giá, nhãn riêng) dù không thêm sức **dự báo**.
>
> Báo cáo đầy đủ: [`docs/reports/feature_ablation.md`](docs/reports/feature_ablation.md). Chạy lại: `python -m src.pipelines.feature_ablation`. Xác nhận backtest 7 fold: [`docs/reports/experiments/feature_backtest.md`](docs/reports/experiments/feature_backtest.md) (`python -m src.experiments.feature_backtest`).

---

## 🚧 Hạn Chế Đã Biết & Hướng Phát Triển

1. **Propensity ≠ Uplift**: khuyến nghị "nhóm cần thuyết phục" mới là giả thuyết. Cần mô hình uplift dựa trên dữ liệu chiến dịch, và mô phỏng ROI phải tính trên lượt mua *tăng thêm*.
2. **Bootstrap theo dòng hơi lạc quan**: một hộ xuất hiện ở nhiều mốc chốt nên các dòng không hoàn toàn độc lập. Backtest 7 fold bổ sung góc nhìn biến động theo thời gian, nhưng chưa có bootstrap theo cụm hộ gia đình.
3. **Nhãn mục tiêu vẫn tính cả chuyến chỉ đổ xăng** là một lượt mua hợp lệ. Nếu bài toán kinh doanh chỉ quan tâm chuyến mua thực phẩm, cần định nghĩa lại $Y$ (loại giỏ KIOSK-GAS đơn thuần).
4. **Trần thông tin**: tinh chỉnh siêu tham số (30 cấu hình) và 27 tính năng nghiên cứu đều chỉ thay đổi ROC-AUC ở mức ≤ 0.002. Muốn vượt trần cần **nguồn dữ liệu mới** (ví dụ dữ liệu ngoài siêu thị, sự kiện cá nhân), không phải thêm biến đổi từ cùng dữ liệu giao dịch.
5. **Chưa có pipeline chấm điểm (inference)** cho một mốc $t_0$ mới, chưa có giám sát drift.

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
# Kết quả: 14 passed (nhãn mục tiêu, chống rò rỉ tương lai, chu kỳ & cửa sổ, tính năng mở rộng, baseline, thống kê, fold backtest)

# Toàn bộ test, gồm 4 integration tests (cần CSV gốc trong sample_data/ và model đã huấn luyện):
python -m pytest tests/ -v
# Kết quả: 19 passed, gồm test kiểm tra số liệu slide EDA và test bất biến: mọi tính năng tại t0 giống hệt khi cắt bỏ dữ liệu sau t0.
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

# (Tùy chọn) Thí nghiệm bổ sung (kết quả ghi vào docs/reports/experiments/, mỗi lệnh vài phút):
python -m src.experiments.hyperparameter_search
python -m src.experiments.feature_backtest
python -m src.experiments.horizon_sensitivity

# (Tùy chọn) Vẽ lại biểu đồ EDA và mô hình cho slide, rồi biên dịch deck (cần XeLaTeX):
python -m src.reporting.eda_deck_figures
python -m src.reporting.eda_figures
python -m src.reporting.model_figures
cd docs/presentation && xelatex presentation.tex && xelatex presentation.tex
```

*Pipeline sẽ tự động tải dữ liệu, xây dựng ma trận đặc trưng qua các mốc thời gian, huấn luyện 3 mô hình (Heuristic, Logistic Regression, LightGBM), xuất file mô hình `models/lightgbm_propensity_model.joblib` và cập nhật các file báo cáo trong `docs/reports/`.*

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
