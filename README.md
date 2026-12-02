# Dự đoán khả năng mua hàng của hộ gia đình

Dự đoán hộ nào sẽ quay lại siêu thị trong **7 ngày tới**, trên bộ dữ liệu Dunnhumby *The Complete Journey* (2.595.732 dòng giao dịch, 2.500 hộ, 711 ngày).

[![pytest](https://img.shields.io/badge/pytest-22%20passed-brightgreen.svg)]() [![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.836-green.svg)]() [![Python](https://img.shields.io/badge/python-3.10-blue.svg)]() [![License](https://img.shields.io/badge/License-MIT-yellow.svg)]()

## Kết quả chính

- **LightGBM**: ROC-AUC **0,836** trên tập kiểm tra (16 cutoff, 40.000 lượt), **0,8425** trung bình qua backtest 7 thời điểm; sai lệch xác suất (ECE) 1,05%; dùng **75** đặc trưng.
- Hơn baseline mạnh nhất (tra bảng số chuyến 60 ngày, 0,822) **+0,014**, hơn Logistic Regression (0,834) **+0,002**; backtest: hơn Logistic ở cả 7/7 thời điểm.
- 10 nhóm theo điểm dự đoán: nhóm cao nhất **97,0%** mua, thấp nhất **9,1%**.
- Tín hiệu mạnh nhất là **nhịp đi chợ**: số chuyến gần đây, tỷ lệ các tuần trước có đi chợ, xác suất quay lại theo lịch sử riêng của hộ.

## Bài toán

Tại mỗi cutoff $t_0$, nhãn $Y = 1$ nếu hộ có ít nhất một giỏ hàng trong $(t_0, t_0 + 7]$. Đặc trưng chỉ dùng dữ liệu đến hết ngày cutoff ($DAY \le t_0$). Cửa sổ 7 ngày cho tỷ lệ mua 52,8%, gần 50/50, và trùng với một tuần đi chợ.

**Làm sạch**: bỏ 942 giỏ có tổng tiền ≤ 0 và 5.164 dòng phiếu giảm giá trùng; còn 275.542 giỏ. 1.699 hộ (68%) không có thông tin nhân khẩu học được giữ với nhãn `UNKNOWN`.

**Chia theo thời gian** (cutoff cách nhau 7 ngày = độ dài cửa sổ nhãn, nên mỗi ngày làm nhãn đúng một lần):

| Tập | Cutoff | Số mẫu | Tỷ lệ mua | Dùng để |
| :--- | :--- | ---: | ---: | :--- |
| Huấn luyện (train) | 200 … 494 (43) | 107.500 | 52,8% | Học mô hình |
| Kiểm định (validation) | 501 … 592 (14) | 35.000 | 53,7% | Baseline, tinh chỉnh, chọn mô hình |
| Kiểm tra (test) | 599 … 704 (16) | 40.000 | 53,5% | Đánh giá cuối |

Cutoff bắt đầu từ ngày 200 để bỏ 20 tuần đầu, khi nhiều hộ chưa gia nhập.

## Quy trình

Mọi lựa chọn dùng tập huấn luyện và kiểm định; tập kiểm tra chỉ để đánh giá cuối.

1. **Baseline**: tra bảng tỷ lệ mua theo số chuyến 60 ngày đạt ROC-AUC 0,826 trên tập kiểm định. Đây là mốc học máy phải vượt.
2. **Đặc trưng**: 254 đặc trưng (51 nhóm), gồm 200 đặc trưng ban đầu và 54 đặc trưng mới rút từ EDA (tần suất × chu kỳ, độ đều đặn CV, số ngày quá hạn so với nhịp quen, cường độ chi tiêu…).
3. **Lọc** (chỉ trên tập huấn luyện): bỏ 2 đặc trưng gần như không đổi và 66 đặc trưng gần trùng (|Spearman| > 0,95, giữ đặc trưng có mutual information cao hơn) → **186**. Điểm trên tập kiểm định không đổi (LightGBM 0,8419 với cả 254 và 186).
4. **Lọc theo mô hình** (186 → **75**): xếp hạng bằng Tree Gain của LightGBM, trung bình 5 seed, **chỉ trên tập huấn luyện**; tập kiểm định chỉ chọn k, theo quy tắc chốt trước (k nhỏ nhất mà ROC-AUC kiểm định không thấp hơn mức tốt nhất quá 0,0002). Backtest 7 thời điểm: LightGBM 0,8425 so với 0,8428 khi dùng cả 186 đặc trưng.
5. **Tinh chỉnh** (chạy trên 186 đặc trưng, giữ nguyên cho bộ 75): Logistic (8 mức C, chọn C = 0,001) và LightGBM (32 cấu hình, chọn `max_depth=6`, `learning_rate=0.0131`, 575 cây, dừng sớm theo log loss). Các cấu hình chỉ chênh nhau trong 0,001.
6. **Chọn mô hình** theo quy tắc chốt trước khi mở tập kiểm tra: ROC-AUC kiểm định cao hơn thắng. LightGBM hơn Logistic 0,0031 → chọn LightGBM.

## Kết quả trên tập kiểm tra

| Cách dự đoán | ROC-AUC | Brier Skill Score | ECE |
| :--- | ---: | ---: | ---: |
| Đoán cùng một tỷ lệ | 0,500 | 0,000 | 0,008 |
| Lặp lại tuần trước | 0,691 | 0,146 | 0,005 |
| Quy tắc đúng nhịp | 0,660 | −0,068 | 0,185 |
| Tra bảng số chuyến 60 ngày | 0,822 | 0,311 | 0,006 |
| Logistic Regression | 0,834 | 0,332 | 0,010 |
| **LightGBM** | **0,836** | **0,337** | 0,010 |

Kiểm định bootstrap ghép cặp (1.000 lần): LightGBM − Logistic = +0,0023 [+0,0015, +0,0030]; LightGBM − tra bảng = +0,0137.

**Backtest 7 thời điểm** (mỗi lần học lại chỉ bằng quá khứ): LightGBM 0,8425 ± 0,0079, Logistic 0,8400, tra bảng 0,8263. Chi tiết: [`docs/reports/`](docs/reports/).

## Hạn chế

- Mô hình dự đoán **ai sẽ mua**, không đo **ai mua thêm nhờ ưu đãi**: cần thử nghiệm A/B hoặc mô hình uplift.
- Một hộ xuất hiện ở 16 cutoff nên bootstrap theo dòng hơi lạc quan; backtest là bằng chứng chắc hơn.
- Chuyến chỉ đổ xăng vẫn tính là một lần mua (1,9% số nhãn "có mua").
- Chỉ tính hộ có mua trong 60 ngày qua, ROC-AUC còn 0,811.
- Bộ 75 đặc trưng được chốt **sau khi** đã xem kết quả kiểm tra, để đơn giản hóa mô hình (điểm giảm khoảng 0,0003); k chỉ được chọn bằng tập kiểm định. Tinh chỉnh chưa chạy lại cho bộ 75.
- Tinh chỉnh và thêm đặc trưng gần như không còn cải thiện: muốn vượt mức ~0,84 cần dữ liệu mới.
- Tập kiểm tra được chấm lại một lần sau khi sửa lỗi dừng sớm (phát hiện qua backtest); kết quả giống hệt trước khi sửa.

## Cấu trúc

```text
src/
  data/loader.py              nạp dữ liệu, gộp giỏ hàng
  features/                   nhãn, 254 đặc trưng, 75 đặc trưng của mô hình (MODEL_FEATURES) trong production.py
  models/                     baseline, Logistic, LightGBM
  evaluation/                 chỉ số, bootstrap
  pipelines/                  train_pipeline, backtest
  experiments/                pool_selection, model_development, …
  reporting/                  hình cho slide và báo cáo
notebooks/                    01 EDA · 02 đặc trưng · 03 toàn bộ quy trình từng bước · 04 10 nhóm · 05 SHAP
docs/presentation/presentation.html   slide (mở bằng trình duyệt, phím ← →)
docs/reports/                 báo cáo và hình
tests/                        22 test (gồm test chống rò rỉ dữ liệu)
```

Notebook 03–05 gọi đúng các hàm trong `src/`, lưu sẵn output từng bước và tự đối chiếu số liệu với `docs/reports/`.

## Chạy lại

```bash
python -m venv .venv && .venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
pip install -e ".[dev]"

python -m pytest tests/                             # 22 test (cần CSV gốc trong sample_data/)
python -m src.pipelines.train_pipeline              # huấn luyện, chấm tập kiểm tra, xuất báo cáo
python -m src.pipelines.backtest                    # backtest 7 thời điểm (~5 phút)
python -m src.experiments.model_development         # baseline, lọc, tinh chỉnh, chọn mô hình (~35 phút)
python -m src.reporting.deck_figures                # vẽ lại hình cho slide
```

Giấy phép MIT.
