# 🛒 Mô Hình Dự Đoán Xác Suất Mua Hàng Hộ Gia Đình (Household Purchase Propensity Model)
### Phân Tích Thực Nghiệm & Học Máy Trên Bộ Dữ Liệu Dunnhumby - The Complete Journey (2.6 Triệu Giao Dịch, 2,500 Hộ Gia Đình)

[![Python 3.10](https://img.shields.io/badge/python-3.10-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests: Passing](https://img.shields.io/badge/pytest-14%20passed-brightgreen.svg)]()
[![Model: LightGBM](https://img.shields.io/badge/Model-LightGBM%20GBDT-orange.svg)]()
[![ROC-AUC: 0.860](https://img.shields.io/badge/ROC--AUC-0.860-green.svg)]()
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
│   │   ├── presentation.tex                    # Deck toàn trình: EDA → mô hình → backtest → ablation (33 slide)
│   │   └── presentation.pdf
│   └── reports/
│       ├── model_performance_summary.md  # Báo cáo tổng hợp hiệu năng mô hình
│       ├── model_performance_summary.json
│       └── figures/                      # 60 biểu đồ (13–18, 33–34 sinh bởi src/reporting/model_figures.py)
├── models/                      # Mô hình LightGBM đã huấn luyện (.joblib, git-ignored)
├── notebooks/                   # Chuỗi 5 Jupyter Notebooks tương tác hoàn chỉnh
│   ├── 01_eda_and_data_quality.ipynb             # Kiểm toán 8 bảng dữ liệu & phân tích chuyên sâu
│   ├── 02_point_in_time_feature_engineering.ipynb  # Kỷ luật Point-in-Time & trích xuất 27 đặc trưng lõi
│   ├── 03_model_training_and_benchmarking.ipynb  # Benchmark Heuristic vs Logistic vs LightGBM
│   ├── 04_business_impact_and_decile_lift.ipynb  # Phân tầng 10 phân vị Decile Lift & ROI Marketing
│   └── 05_model_explainability_and_shap.ipynb    # Giải thích toàn cục/cục bộ qua SHAP & Playbook
├── sample_data/                 # Thư mục chứa 8 file CSV gốc từ Dunnhumby
├── src/                         # Gói mã nguồn Python chuẩn mực (Clean Architecture)
│   ├── config/settings.py       # Cấu hình cửa sổ thời gian, đường dẫn, siêu tham số
│   ├── data/loader.py           # Ingestion tối ưu RAM (downcasting) & tổng hợp giỏ hàng
│   ├── features/
│   │   ├── time_windows.py      # Sinh nhãn Point-in-Time trượt qua các mốc thời gian
│   │   └── feature_builder.py   # 27 tính năng lõi + 14 tính năng mở rộng từ EDA (opt-in, phục vụ ablation)
│   ├── models/
│   │   ├── baselines.py         # Heuristic (Urgency Ratio), quy tắc tần suất & Logistic Regression (one-hot)
│   │   └── trainer.py           # LightGBM GBDT + Early Stopping + SHAP
│   ├── evaluation/
│   │   ├── metrics.py           # PR-AUC, ROC-AUC, Brier Score, ECE, Decile Lift Table
│   │   └── statistics.py        # Bootstrap CI & kiểm định bootstrap ghép cặp
│   └── pipelines/
│       ├── train_pipeline.py    # Luồng huấn luyện, kiểm thử và xuất báo cáo tự động
│       ├── backtest.py          # Backtest cuốn chiếu 7 mốc thời gian
│       └── feature_ablation.py  # Thí nghiệm ablation các nhóm tính năng mở rộng từ EDA
│   └── reporting/
│       └── model_figures.py     # Vẽ lại các biểu đồ mô hình cho slide (ROC + CI, backtest, ablation…)
├── tests/
│   └── test_data_quality.py     # 11 unit tests + 3 integration tests (chống rò rỉ, thống kê, data contracts)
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
1. **Căn cứ chọn cửa sổ 14 ngày**: Chu kỳ đi chợ có trung vị 2.0 ngày, trung bình 5.67 ngày; 82.0% khách quay lại trong 7 ngày và 92.4% trong 14 ngày. Cửa sổ 14 ngày cân bằng hoàn hảo giữa khả năng phân hóa hành vi và độ trễ vận hành chiến dịch.
2. **Phân phối giá trị giỏ hàng (Log-Normal)**: Đa số đi chợ hết \$17.18 (trung vị), nhưng các giỏ lớn kéo trung bình lên \$29.24. Cần áp dụng biến đổi $\ln(1 + \text{Spend})$ để nén ngoại lai khi đưa vào mô hình.
3. **Tương tác Độ trễ (Recency) & Tần suất (Frequency)**: Khách vừa đi chợ 2–3 hôm trước có xác suất quay lại 96%, nhưng bỏ đi >30 ngày chỉ còn 17%. Khách quen (tần suất cao) duy trì xác suất quay lại gấp đôi khách lạ ngay cả khi cùng một khoảng thời gian vắng mặt.
4. **Sức mạnh của độ rộng ngành hàng (Category Breadth)**: Khách mua đa dạng nhiều ngành hàng (rau củ, thịt cá, đồ gia dụng) có xác suất quay lại tăng từ 64.0% lên 83.7% (+19.7%), tạo sự gắn bó bền vững hơn là chỉ tập trung tăng số tiền chi tiêu.
5. **Hàng tươi sống - Chuông báo động chu kỳ tiêu dùng**: Do có hạn sử dụng ngắn, khách vừa mua đồ tươi 3 ngày trước đạt 90.0% quay lại, nhưng quá 14 ngày không mua đồ tươi tỷ lệ này giảm sâu xuống 37.7%.
6. **Chiến dịch tiếp thị & Phiếu giảm giá**: Có chiến dịch kích hoạt tại thời điểm quan sát nâng xác suất quay lại lên 86.8% (so với 59.9% khi không có). Phiếu giảm giá toàn giỏ (Type A/B) hiệu quả gấp đôi phiếu giảm giá 1 món (Type C).
7. **Tính đại diện của nhóm thông tin khuyết thiếu (UNKNOWN)**: 1,699 hộ gia đình giấu thông tin nhân khẩu học vẫn đi chợ với tỷ lệ quay lại 68.4% (tương đồng 68.2% ở nhóm khai báo đầy đủ), chứng minh dữ liệu khuyết thiếu ngẫu nhiên và an toàn giữ lại 100% mẫu.
8. **Phân khúc khách hàng RFM**: 541 hộ VIP gánh 54.3% doanh thu siêu thị. Nhóm 52 hộ "Nguy cơ rời bỏ" (từng chi tiêu rất lớn nhưng đã vắng mặt gần 3 tháng) cần được kích hoạt chiến dịch win-back khẩn cấp để cứu vãn \$244K doanh thu.
9. **Mức độ tập trung doanh thu (Lorenz & Gini)**: Hệ số Gini = 0.5028. Cần tới 44% số hộ gia đình để tạo ra 80% doanh thu, chứng minh ngành hàng tiêu dùng thiết yếu không tuân theo quy luật Pareto 80/20 cực đoan.
10. **Tỷ trọng thâm nhập nhãn hàng riêng (Private Label)**: Nhãn hàng riêng chiếm 51.6% doanh số ngành bánh (PASTRY), nhưng mới đạt 5.0% ở quầy thịt tươi và 9.4% ở quầy mỹ phẩm/gia dụng -> Dư địa lớn để mở rộng nhãn riêng nhằm gia tăng biên lợi nhuận thêm 5–12%.

### 🔬 6 Phát Hiện Chuyên Sâu Mới (Deep-Dive Insights):
1. **Kiểm toán chuỗi thời gian mở rộng mẫu (Panel Onboarding)**: 20 tuần đầu là giai đoạn tuyển mẫu (số hộ hoạt động tăng từ 390 lên 1,336 hộ/tuần, doanh thu tăng từ \$22.5K lên \$84K/tuần); từ tuần 21–102 số lượng hộ mới ổn định hoàn toàn. Cần phân tích theo nhóm gia nhập (cohort) để tránh nhầm lẫn sự mở rộng mẫu với tăng trưởng thực tế của siêu thị.
2. **Nhịp mua đều đặn (Inter-purchase Regularity)**: Hộ gia đình có thói quen đi chợ đúng ngày cố định ($CV \le 0.65$) đạt xác suất quay lại 14 ngày lên tới **86.1%**, cao hơn **+5.6%** so với nhóm đi chợ thất thường ($CV > 0.85$, đạt 80.5%).
3. **Tách biệt giỏ xăng (KIOSK-GAS)**: Trong 22,056 giỏ hàng có xăng, có tới **95.7% (21,108 giỏ) chỉ mua xăng đơn thuần** với AOV \$24.83. Trong khi đó, giỏ thực phẩm 1 ngành hàng chỉ có AOV \$8.83. Việc tách riêng trạm xăng giúp định giá đúng giá trị thực của chuyến đi chợ.
4. **Cơ hội bán chéo sản phẩm vi mô (Cross-sell Affinities)**:
   - *Mì khô/Pasta $\to$ Sốt mì*: Xuất hiện trong 6,423 giỏ, tỷ lệ đính kèm đạt **45.8%** (gấp **10.7 lần** tỷ lệ nền 4.3%).
   - *Phô mai $\to$ Thịt nguội*: Xuất hiện trong 7,132 giỏ, tỷ lệ đính kèm đạt **63.0%** (gấp **4.4 lần** tỷ lệ nền 14.3%).
   - *Giấy vệ sinh $\to$ Khăn giấy cuộn*: Xuất hiện trong 3,743 giỏ, tỷ lệ đính kèm đạt **27.5%** (gấp **3.2 lần** tỷ lệ nền 8.5%).
5. **Cấu trúc chiết khấu niêm yết (Markdowns)**: Dù quầy tạp hóa chiếm số tiền giảm giá lớn nhất (\$817.5K / 58.4%), nhưng riêng hai ngành thịt và hải sản đóng gói chịu mức giảm giá sâu nhất (**22.5% – 25.3%**, tiêu tốn \$296K) $\to$ Cần ưu tiên rà soát lại chính sách định giá và bảo quản hàng tươi sống.
6. **Hiệu ứng phiếu giảm giá trong cùng hộ gia đình (Within-Household Lift)**: So sánh trên 1,856 hộ có cả hai loại giao dịch, giá trị giỏ hàng trung bình khi dùng coupon đạt **\$68.17**, cao hơn **+140.8%** so với khi không dùng coupon (**\$28.31**). Kết quả khẳng định coupon kích thích khách mua nhiều hàng hơn trong cùng một chuyến đi, chứ không chỉ chọn lọc nhóm khách VIP vốn dĩ giàu có.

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
| 🌲 **LightGBM GBDT** | **0.8600** [0.850, 0.871] | **0.349** [0.325, 0.373] | **0.1363** | **0.419** | 0.0241 | **0.9350** | **28.0%** |
| 📈 Logistic Regression (số + one-hot nhân khẩu) | 0.8543 [0.844, 0.865] | 0.336 [0.311, 0.362] | 0.1391 | 0.428 | **0.0223** | 0.9317 | 27.9% |
| 📏 Heuristic "đúng nhịp" (urgency ≤ 1.2) | 0.6059 [0.587, 0.623] | −0.400 [−0.455, −0.352] | 0.2932 | 1.120 | 0.2094 | 0.7808 | 22.2% |

*Khoảng tin cậy 95% từ 1,000 lần bootstrap trên tập Test. Mô hình dùng 27 tính năng lõi.*

**Kiểm định bootstrap ghép cặp** (hai mô hình được chấm trên cùng các mẫu bootstrap, nên nhiễu chung triệt tiêu):

| So sánh | Δ ROC-AUC [95% CI] | Δ Brier Skill Score [95% CI] |
| :--- | :---: | :---: |
| LightGBM − Logistic Regression | **+0.0057** [+0.0030, +0.0083] | **+0.013** [+0.007, +0.019] |
| LightGBM − Heuristic | +0.254 [+0.237, +0.274] | +0.749 [+0.696, +0.801] |

> [!IMPORTANT]
> **Đọc kết quả một cách trung thực:**
> - **PR-AUC không phải chỉ số chính**: với tỷ lệ mua cơ sở 70%, PR-AUC của một mô hình ngẫu nhiên đã ≈ 0.70, và Top Decile Lift tối đa về lý thuyết chỉ là $1/0.7014 \approx 1.43\times$. Vì vậy dự án ưu tiên **ROC-AUC** và **Brier Skill Score** (mức cải thiện Brier so với việc luôn đoán tỷ lệ cơ sở).
> - **LightGBM tốt hơn Logistic Regression một cách nhỏ nhưng thật**: khoảng tin cậy riêng của hai mô hình chồng nhau, nhưng kiểm định ghép cặp cho thấy chênh lệch +0.0057 ROC-AUC nằm hoàn toàn trên 0. Backtest 7 mốc (mục 4b) xác nhận LightGBM thắng ở **cả 7/7 fold**.
> - **So sánh công bằng**: Logistic Regression được dùng cả nhân khẩu học (one-hot). `primary_store_id` đã bị loại khỏi mô hình vì mã cửa hàng không có thứ tự số; trên Validation, loại bỏ không làm giảm hiệu năng (0.8697 vs 0.8697), còn mã hóa thành biến phân loại 228 mức thì bị overfit (0.8672).
> - **Xác suất đầu ra đã sát thực tế** (ECE ≈ 2%). Đã thử thêm hiệu chuẩn Isotonic: không cải thiện đáng kể, nên đã loại bỏ.

---

## 📆 4b. Backtest Cuốn Chiếu (Rolling-Origin, 7 Mốc Thời Gian)

Một tập test duy nhất chưa đủ để kết luận. Mỗi fold huấn luyện lại toàn bộ mô hình chỉ bằng dữ liệu quá khứ: train ở các mốc 200…T−60, early stopping ở T−30, test ở mốc T. Mọi cửa sổ nhãn train/val đều kết thúc trước T. Fold có 22,500–37,500 dòng train.

| Mô hình | ROC-AUC (TB ± std, 7 fold) | Brier Skill Score (TB ± std) |
| :--- | :---: | :---: |
| 🌲 **LightGBM** | **0.8664 ± 0.0087** | **0.361 ± 0.023** |
| 📈 Logistic Regression | 0.8630 ± 0.0092 | 0.359 ± 0.023 |
| 🔢 Quy tắc tần suất *(tham chiếu)* | 0.8523 ± 0.0056 | 0.340 ± 0.014 |
| 📏 Heuristic "đúng nhịp" | 0.6042 ± 0.0062 | −0.384 ± 0.023 |

| So sánh (ROC-AUC, ghép cặp trong từng fold) | LightGBM tốt hơn | Δ trung bình | Fold có CI 95% loại trừ 0 |
| :--- | :---: | :---: | :---: |
| LightGBM − Logistic Regression | **7 / 7** | +0.0035 | 3 / 7 (đều là 3 fold gần nhất, nhiều dữ liệu train nhất) |
| LightGBM − Quy tắc tần suất | **7 / 7** | +0.0141 | 6 / 7 |

> [!NOTE]
> - **Quy tắc tần suất** là một bảng tra đơn giản: tỷ lệ mua thực tế trên tập train của nhóm hộ có cùng số chuyến đi chợ trong 60 ngày. Chỉ riêng một tính năng này đã đạt ROC-AUC 0.852. **Toàn bộ phần học máy đa biến chỉ thêm được khoảng +0.014 ROC-AUC**, vì phần lớn tín hiệu dự báo nằm ở tần suất đi chợ.
> - **LightGBM vs Logistic Regression**: thắng 7/7 fold (kiểm định dấu, p ≈ 0.016 hai phía), nhưng mức chênh nhỏ (+0.0035) và hai mô hình gần như ngang nhau về Brier Skill Score. Logistic Regression đơn giản, dễ giải thích hơn và vẫn là một lựa chọn triển khai hợp lý.
> - Hiệu năng ổn định theo thời gian (độ lệch chuẩn ROC-AUC < 0.01). Không thấy dấu hiệu suy giảm khi đi về cuối dữ liệu.
>
> Báo cáo đầy đủ theo từng fold: [`docs/reports/backtest_summary.md`](docs/reports/backtest_summary.md).

---

## 📈 5. Bảng Phân Tầng 10 Phân Vị (Decile Lift Table, LightGBM)

Khi triển khai thực tế vào các chiến dịch Marketing / CRM, khách hàng được xếp hạng theo xác suất dự đoán từ cao xuống thấp và chia thành 10 phân vị (mỗi phân vị gồm 500 lượt quan sát hộ × mốc chốt):

| Nhóm Phân Vị (Decile) | Số Lượt | Khách Mua Thực Tế | Xác Suất Dự Báo TB | Tỷ Lệ Mua Thực Tế | Hệ Số Nâng (Lift) | Tỷ Lệ Tích Lũy (Gains) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Decile 1 (Cao nhất)** | 500 | 497 | **98.0%** | **99.4%** | **1.42x** | 14.2% |
| **Decile 2** | 500 | 484 | **96.5%** | **96.8%** | **1.38x** | 28.0% |
| **Decile 3** | 500 | 480 | **93.5%** | **96.0%** | **1.37x** | 41.7% |
| **Decile 4** | 500 | 451 | **88.6%** | **90.2%** | **1.29x** | 54.5% |
| **Decile 5** | 500 | 417 | **81.2%** | **83.4%** | **1.19x** | 66.4% |
| **Decile 6** | 500 | 351 | **70.8%** | **70.2%** | **1.00x** | 76.4% |
| **Decile 7** | 500 | 313 | **58.4%** | **62.6%** | **0.89x** | 85.3% |
| **Decile 8** | 500 | 255 | **47.6%** | **51.0%** | **0.73x** | 92.6% |
| **Decile 9** | 500 | 173 | **33.8%** | **34.6%** | **0.49x** | 97.5% |
| **Decile 10 (Thấp nhất)** | 500 | 86 | **17.0%** | **17.2%** | **0.25x** | 100.0% |

> [!TIP]
> **Ứng dụng thực tiễn (giả thuyết cần kiểm chứng)**:
> - Nhóm **Decile 1–3**: tỷ lệ mua tự nhiên **96%–99%**, nhiều khả năng không cần voucher (Organic Buyers).
> - Nhóm **Decile 6–8**: tỷ lệ mua **51%–70%**, là ứng viên cho nhóm "cần thuyết phục" (Persuadable).
>
> ⚠️ Mô hình propensity chỉ dự đoán *ai sẽ mua*, không đo *ai mua thêm nhờ được tác động*. Muốn khẳng định nhóm "Persuadable" cần mô hình **uplift** hoặc thí nghiệm A/B (xem mục Hạn chế).

---

## 🧠 6. Phân Tích Độ Quan Trọng Của Tính Năng & SHAP Explainability

| Hạng | Tên Tính Năng (Feature) | Độ Quan Trọng (Tree Gain) | Tác Động SHAP TB | Ý Nghĩa Kinh Doanh |
| :---: | :--- | :---: | :---: | :--- |
| **1** | `baskets_count_60d` | 72,793.4 | 0.5074 | Tần suất mua hàng trung hạn (60 ngày), thước đo nhịp sống cốt lõi |
| **2** | `baskets_count_90d` | 41,441.6 | 0.3116 | Độ ổn định mua sắm dài hạn trong quý |
| **3** | `baskets_count_30d` | 13,994.3 | 0.1944 | Tần suất mua sắm trong tháng vừa qua |
| **4** | `days_since_last_basket` | 11,439.6 | 0.1757 | Số ngày kể từ giỏ hàng gần nhất (Recency kinh điển) |
| **5** | `std_inter_trip` | 5,962.0 | 0.1350 | Độ biến động chu kỳ đi chợ (đi đều đặn vs thất thường) |
| **6** | `baskets_count_180d` | 5,428.5 | 0.0938 | Tần suất mua sắm nửa năm |
| **7** | `spend_30d` | 3,505.6 | 0.1039 | Tổng ngân sách chi tiêu gần nhất |
| **8** | `urgency_ratio` | 2,840.5 | 0.0479 | Tỷ lệ quá hạn chu kỳ cá nhân hóa (Recency / Chu kỳ trung vị) |
| **9** | `frequency_momentum_30_vs_90` | 2,301.2 | 0.0494 | Gia tốc tần suất (30 ngày gần đây tăng tốc hay đang nguội dần) |
| **10** | `days_since_last_perishable` | 2,299.8 | 0.0503 | Số ngày kể từ lần mua đồ tươi sống cuối |

---

## 🧪 6b. Thí Nghiệm Ablation: Đưa Insight EDA Thành Tính Năng

Mỗi phát hiện EDA được chuyển thành tính năng Point-in-Time (chỉ dùng dữ liệu $DAY \le t_0$), chia thành 6 nhóm (14 tính năng). Từng nhóm được thêm vào 27 tính năng lõi rồi so sánh. **Quyết định dựa trên tập Validation; tập Test chỉ để báo cáo.** LightGBM lấy trung bình 3 seed.

| Nhóm tính năng | Căn cứ EDA | Tính năng | Δ Val ROC-AUC | Δ Test ROC-AUC |
| :--- | :--- | :--- | :---: | :---: |
| Độ rộng ngành hàng | 64.0% → 83.7% khi mua nhiều ngành | `dept_breadth_90d`, `avg_departments_per_basket_90d` | −0.0002 | +0.0001 |
| Giỏ chỉ đổ xăng | 95.7% giỏ có xăng chỉ mua xăng | `gas_only_trip_ratio_90d`, `non_gas_baskets_count_30d` | +0.0001 | +0.0001 |
| Nhịp đều đặn (CV) | CV ≤ 0.65: 86.1% vs CV > 0.85: 80.5% | `cv_inter_trip` | −0.0001 | +0.0001 |
| Cơ cấu giỏ | Nhãn riêng, đồ tươi | `private_label_share_90d`, `perishable_spend_ratio_90d` | +0.0003 | +0.0002 |
| Coupon & chiến dịch | Chiến dịch 86.8% vs 59.9% | 5 tính năng (tỷ lệ giỏ dùng coupon, ngày từ lần đổi coupon, số chiến dịch…) | +0.0001 | +0.0002 |
| Trưng bày / tờ rơi (`causal_data`) | 36.8M dòng, tổng hợp bằng Polars | `primary_store_display_items`, `primary_store_mailer_items` | −0.0001 | +0.0001 |
| **Tất cả (41 tính năng)** | | | **−0.0005** | **+0.0000** |

*Nhiễu giữa các seed: ±0.0001–0.0003.*

> [!IMPORTANT]
> **Kết luận: không nhóm nào cải thiện mô hình một cách có ý nghĩa**, nên mô hình production giữ 27 tính năng lõi. Các insight EDA không sai: chúng là hiệu ứng **đơn biến**. Khi đưa vào mô hình đa biến, thông tin của chúng đã nằm sẵn trong các tính năng tần suất/recency. Ví dụ `dept_breadth_90d` tương quan Spearman **0.79** với `baskets_count_60d`, còn `non_gas_baskets_count_30d` tương quan **0.93**. Khách mua nhiều ngành hàng chủ yếu vì họ đi chợ nhiều lần.
>
> Các insight này vẫn có giá trị **kinh doanh** (cross-sell, định giá, nhãn riêng) dù không giúp **dự báo**. Báo cáo đầy đủ: [`docs/reports/feature_ablation.md`](docs/reports/feature_ablation.md). Chạy lại: `python -m src.pipelines.feature_ablation`.

---

## 🚧 Hạn Chế Đã Biết & Hướng Phát Triển

1. **Propensity ≠ Uplift**: khuyến nghị "nhóm cần thuyết phục" mới là giả thuyết. Cần mô hình uplift dựa trên dữ liệu chiến dịch, và mô phỏng ROI phải tính trên lượt mua *tăng thêm*.
2. **Bootstrap theo dòng hơi lạc quan**: một hộ xuất hiện ở nhiều mốc chốt nên các dòng không hoàn toàn độc lập. Backtest 7 fold bổ sung góc nhìn biến động theo thời gian, nhưng chưa có bootstrap theo cụm hộ gia đình.
3. **Nhãn mục tiêu vẫn tính cả chuyến chỉ đổ xăng** là một lượt mua hợp lệ. Nếu bài toán kinh doanh chỉ quan tâm chuyến mua thực phẩm, cần định nghĩa lại $Y$ (loại giỏ KIOSK-GAS đơn thuần).
4. **Chưa tinh chỉnh siêu tham số** (Optuna). Với khoảng cách nhỏ giữa LightGBM và Logistic Regression, lợi ích kỳ vọng cũng nhỏ.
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
# Kết quả: 11 passed (nhãn mục tiêu, chống rò rỉ tương lai, tính năng mở rộng, baseline, thống kê, fold backtest)

# Toàn bộ test, gồm 3 integration tests (cần CSV gốc trong sample_data/ và model đã huấn luyện):
python -m pytest tests/ -v
# Kết quả: 14 passed. Integration tests tự động skip nếu thiếu dữ liệu hoặc model.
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

# (Tùy chọn) Vẽ lại biểu đồ mô hình cho slide, rồi biên dịch deck (cần XeLaTeX):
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

---

## ⚖️ Giấy Phép & Tác Quyền
Dự án được phát triển và công bố theo giấy phép MIT License. Toàn bộ mã nguồn mở phục vụ mục đích nghiên cứu, học tập và ứng dụng thực tiễn trong ngành khoa học dữ liệu bán lẻ.
