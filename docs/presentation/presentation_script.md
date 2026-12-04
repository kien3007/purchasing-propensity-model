# Kịch bản trình bày: Dự đoán khả năng mua hàng của hộ gia đình

Dùng kèm `index.html` (21 slide, phím ← → để chuyển). Mỗi slide có:
- **Mục tiêu**: người nghe cần nhớ điều gì.
- **Nói**: lời gợi ý, nói tự nhiên theo ý, không cần đọc thuộc.
- **Chỉ vào**: phần trên hình nên chỉ khi nói.
- **Chuyển**: câu nối sang slide sau.

Thời lượng gợi ý khoảng 20 phút: mở đầu và dữ liệu 3 phút, EDA 7 phút, mô hình 8 phút, kết 2 phút.

**Mạch chung của cả bài** (nên nhớ để không bị lạc khi nói):
> Siêu thị cần biết **ai sẽ quay lại trong 7 ngày tới** → EDA tìm ra **nhịp đi chợ là tín hiệu mạnh nhất** → dựng baseline đơn giản từ tín hiệu đó → học máy kết hợp thêm nhiều tín hiệu, **vượt baseline một cách nhất quán** và cho **xác suất đáng tin** → dùng để chia khách và ưu tiên giữ chân.

---

## Phần mở đầu và dữ liệu

### Bìa
- **Nói**: "Bài toán của em là dự đoán hộ gia đình nào sẽ quay lại siêu thị trong 7 ngày tới, trên dữ liệu thật của chuỗi siêu thị Dunnhumby."

### 01. Tổng quan dữ liệu
- **Mục tiêu**: hiểu dữ liệu có gì.
- **Nói**: "Dữ liệu gồm 2,6 triệu dòng giao dịch của 2.500 hộ trong 711 ngày, chia thành 8 bảng. Tổng cộng có 276.484 chuyến mua hàng. Bảng giao dịch dùng để tạo cả nhãn lẫn đặc trưng, các bảng còn lại chỉ dùng để tạo đặc trưng."
- **Chỉ vào**: danh sách bảng, nhấn vào `transaction_data` là bảng chính.
- **Chuyển**: "Trước khi phân tích, em kiểm tra chất lượng dữ liệu."

### 02. Xử lí dữ liệu
- **Mục tiêu**: dữ liệu sạch, gần như không mất gì.
- **Nói**: "Có ba vấn đề. Một là 942 chuyến mua hàng có tổng SALES_VALUE bằng 0, có thể là nhiễu hoặc lỗi hệ thống, em bỏ, chỉ 0,34%. Hai là 5.164 dòng phiếu giảm giá bị trùng y hệt, em bỏ bản trùng. Ba là 68% số hộ không có thông tin nhân khẩu học: em **không bỏ** mà gán nhãn UNKNOWN, lý do sẽ trình bày ở slide 9. Các giá trị lớn bất thường em kiểm tra và giữ lại, riêng số lượng rất lớn đến từ trạm xăng thì đánh dấu riêng."
- **Chỉ vào**: ba thẻ trên cùng; dòng "Số lượng mỗi chuyến mua hàng" có nhãn "Đánh dấu".
- **Chuyển**: "Dữ liệu đã sạch. Bước tiếp theo là đặt bài toán cho đúng."

---

## Phần khám phá dữ liệu (EDA)

### 03. Lựa chọn cutoff và cửa sổ dự đoán
- **Mục tiêu**: vì sao cutoff bắt đầu từ ngày 200 và vì sao dự đoán trong 7 ngày.
- **Nói (hình trái)**: "Ở những tuần đầu, nhiều hộ chưa gia nhập dữ liệu nên số hộ có mua mỗi tuần tăng dần. Đây là do thiếu dữ liệu, không phải hành vi thật. Từ khoảng tuần 20 số hộ có mua mới đi ngang, nên em đặt cutoff từ ngày 200 để mọi hộ đều đủ lịch sử."
- **Nói (hình phải)**: "Cửa sổ càng dài thì càng nhiều hộ có mua, nhãn bị lệch về một phía. Với 7 ngày, 52,8% hộ quay lại, gần 50/50 nên dễ phân biệt khách, và ổn định qua các cutoff (lệch khoảng ±1,6%). 7 ngày cũng trọn một tuần, đủ cả ngày thường và cuối tuần, khớp với nhịp ra quyết định khuyến mãi hằng tuần."
- **Nói (kết luận)**: "Vậy bài toán là: tại mỗi cutoff, dự đoán hộ có ít nhất một chuyến mua hàng trong 7 ngày tới không. Có thì nhãn bằng 1."
- **Chỉ vào**: bên trái, 20 tuần đầu số hộ tăng dần rồi đi ngang và vạch cam ngày 200; bên phải, điểm 7 ngày trên đường cong.
- **Chuyển**: "Với cutoff từ ngày 200 và cửa sổ 7 ngày, em dựng dữ liệu như sau."

### 04. Cách chia dữ liệu cho bài toán
- **Mục tiêu**: chia theo thời gian, không rò rỉ tương lai.
- **Nói**: "Mỗi mẫu là một hộ tại một cutoff. Đặc trưng chỉ dùng dữ liệu đến hết ngày cutoff, nhãn dùng 7 ngày sau đó. Em chia theo thời gian chứ không xáo ngẫu nhiên: 43 cutoff đầu để huấn luyện, 14 cutoff tiếp theo để kiểm định và chọn mô hình, 16 cutoff cuối để kiểm tra. Các cutoff cách nhau đúng 7 ngày nên mỗi ngày chỉ làm nhãn một lần, không chồng lên nhau."
- **Chỉ vào**: hộp trên cùng (lịch sử → đặc trưng, 7 ngày sau → đáp án); ba dải huấn luyện, kiểm định, kiểm tra.
- **Chuyển**: "Với cách chia đó, em bắt đầu tìm tín hiệu, trước hết là ba thước đo RFM."

### 05. Tín hiệu từ recency, frequency và monetary
- **Mục tiêu**: trong ba thước đo RFM, frequency nổi bật nhất; recency hỗ trợ, cho biết tín hiệu frequency còn hiệu lực không; monetary chỉ là tín hiệu phụ.
- **Nói (giới thiệu)**: "Em dùng ba thước đo RFM quen thuộc trong bán lẻ, tính trên toàn bộ lịch sử trước cutoff: R là số ngày từ lần mua cuối, F là tổng số chuyến mua hàng, M là chi tiêu trung bình mỗi chuyến. Mỗi thước đo chia thành 5 nhóm bằng nhau theo ngũ phân vị trên tập train. Mỗi ô là tỷ lệ hộ quay lại trong 7 ngày."
- **Nói (R × F, bên trái)**: "Đọc hàng trên cùng, hộ vừa ghé 0–1 ngày: đi càng nhiều thì càng dễ quay lại, từ 33,2% ở nhóm 1–11 chuyến lên 93,4% ở nhóm ≥ 73 chuyến. Frequency là tín hiệu nổi bật nhất. Nhưng xuống hàng cuối, hộ đã vắng từ 28 ngày trở lên: dù đi nhiều đến đâu cũng chỉ còn khoảng 10–21%. Recency cho biết tín hiệu frequency còn hiệu lực hay không."
- **Nói (R × M, bên phải)**: "Bên phải thay F bằng M. Đọc theo hàng ngang thì màu gần như không đổi, màu chỉ đổi theo hàng dọc, tức là do recency. Chi nhiều hay ít mỗi chuyến gần như không giúp phân biệt ai sẽ quay lại, nên monetary chỉ là tín hiệu phụ."
- **Chỉ vào**: hàng trên cùng của R × F từ trái sang phải; hàng dưới cùng của R × F; một hàng ngang bất kỳ của R × M.
- **Nếu bị hỏi vì sao nói F mạnh nhất mà không phải R**: khi dùng từng thước đo riêng để xếp hạng hộ trên tập train (không huấn luyện mô hình), ROC-AUC của F là 0,772, R là 0,747, M là 0,524 (0,5 là đoán ngẫu nhiên). Ghép R với F lên 0,799, thêm M vào không tăng. R giống một "công tắc": khi hộ đã vắng lâu thì F mất tác dụng, nên hai tín hiệu bổ sung cho nhau.
- **Nếu bị hỏi vì sao chia theo ngũ phân vị**: mỗi nhóm có đúng 20% số mẫu nên ô nào cũng đủ dữ liệu, ranh giới khách quan, không chọn tay; đây cũng là cách chấm điểm RFM 1–5 phổ biến trong bán lẻ.
- **Nếu bị hỏi vì sao các khoảng bị trùng đầu mút (1–11, 11–23…)**: nhãn ghi giá trị nhỏ nhất và lớn nhất trong mỗi nhóm. Nhiều mẫu có cùng giá trị (ví dụ cùng 11 chuyến) nên được chia sang hai nhóm kề nhau để mỗi nhóm đủ 20%.
- **Nếu bị hỏi vì sao ở hàng 0–1 ngày, M càng cao lại quay lại ít hơn một chút (79,4% → 71,5%)**: một cách giải thích có thể là hộ chi nhiều mỗi chuyến thường mua dự trữ, nên chu kỳ quay lại dài hơn. Mức chênh nhỏ so với chênh lệch theo R và F.
- **Nếu bị hỏi tỷ lệ mỗi ô tính thế nào**: tại mỗi cutoff trong 43 cutoff train, tính tỷ lệ có ít nhất một chuyến mua hàng trong 7 ngày sau cutoff của các hộ trong ô, rồi lấy trung bình qua các cutoff. Hộ chưa mua lần nào trước cutoff không có R và M nên không nằm trong hình.
- **Nếu bị hỏi tổng số chuyến có phụ thuộc cutoff không**: có, cutoff càng muộn thì lịch sử càng dài (trung vị 16 chuyến ở ngày 200, 50 chuyến ở ngày 494); mô hình xử lý bằng các đặc trưng theo cửa sổ cố định (7–365 ngày).
- **Nếu bị hỏi khách quen chiếm bao nhiêu lưu lượng**: trong ngày 201–501, 36,2% hộ đi từ 50 chuyến trở lên tạo 73,7% số chuyến; 25,9% hộ đi từ 15 chuyến trở xuống chỉ tạo 3,8%.
- **Chuyển**: "Không chỉ đi nhiều hay ít, mà đi đều hay không cũng quan trọng."

### 06. Tín hiệu từ regularity
- **Mục tiêu**: độ đều đặn là tín hiệu riêng, và đo được cho phần lớn số hộ.
- **Nói (pie chart bên trái)**: "Muốn đo độ đều thì hộ phải có đủ lịch sử: em chỉ tính cho hộ có ít nhất 6 ngày đi chợ trước cutoff. Mỗi cutoff có khoảng 2.257 hộ đạt điều kiện này, tức 90,3%; chỉ 243 hộ, 9,7%, là chưa đủ."
- **Nói (biểu đồ cột bên phải)**: "Trong các hộ đó, em đo độ đều bằng hệ số biến thiên (CV) của khoảng cách giữa các ngày đi chợ, và chia làm hai nhóm theo ngưỡng CV = 0,85. Hộ đi chợ bình thường quay lại 66,5%, hộ thất thường chỉ 50,1%. Và nhóm thất thường chiếm tới 56%, nên đây là tín hiệu đáng đưa vào mô hình."
- **Chỉ vào**: lát lớn của pie (≥ 6 ngày) rồi sang cột thất thường, so với đường trung bình 57,4%.
- **Nếu bị hỏi 243 hộ < 6 ngày đi chợ thì sao**: tỷ lệ quay lại trong 7 ngày của nhóm này chỉ khoảng 10,0% (trung bình 43 cutoff train); phần lớn là hộ mới hoặc gần như không đi chợ. Mô hình vẫn dự đoán cho họ, dựa vào các đặc trưng khác như recency và frequency.
- **Nếu bị hỏi 6 ngày đi chợ có giống 6 chuyến mua hàng không**: không. Một chuyến mua hàng là một BASKET_ID; một ngày đi chợ là một ngày có ít nhất một chuyến, nên hai chuyến trong cùng ngày chỉ tính là một ngày. Có ≥ 6 ngày đi chợ thì chắc chắn có ≥ 6 chuyến, nhưng ngược lại thì chưa chắc.
- **Nếu bị hỏi vì sao CV tính theo ngày đi chợ chứ không theo chuyến**: nếu tính theo chuyến, hai chuyến cùng ngày tạo ra khoảng cách 0 ngày, làm CV bị đội lên và hộ trông "thất thường" dù thực ra đi rất đều, chỉ là có hôm ghé hai lần. Tính theo ngày đi chợ mới đo đúng nhịp quay lại cửa hàng.
- **Nếu bị hỏi vì sao chọn ngưỡng 6 ngày**: đây là ngưỡng thực dụng lấy từ notebook EDA ban đầu, không phải kết quả tối ưu hay kiểm định. 6 ngày đi chợ cho 5 khoảng cách. Ít hơn thì CV rất nhiễu: 1 khoảng cách thì không tính được độ lệch chuẩn, 2–3 khoảng cách thì chỉ một lần đi trễ là CV nhảy vọt và hộ bị xếp "thất thường" một cách ngẫu nhiên. 5 khoảng cách là mức tối thiểu hợp lý mà vẫn giữ được khoảng 90% số hộ.
- **Nếu bị hỏi ngưỡng 6 ngày có ảnh hưởng mô hình không**: không. Ngưỡng này chỉ dùng cho hình EDA. Các đặc trưng regularity trong mô hình có điều kiện riêng: `cv_inter_trip` chỉ cần ≥ 2 khoảng cách, `cv_gap_30d` … `cv_gap_365d` tính theo từng cửa sổ thời gian; hộ không đủ dữ liệu thì đặc trưng để trống và mô hình tự xử lý.
- **Nếu bị hỏi đường gạch ngang là gì, sao không phải 52,8%**: đó là tỷ lệ quay lại chung của chính các hộ trên hình (hộ có ít nhất 6 ngày đi chợ trước cutoff), bằng trung bình có trọng số của hai cột theo số hộ: (994 × 66,5% + 1.263 × 50,1%) / 2.257 ≈ 57,4%. Cao hơn 52,8% vì hộ quá ít lịch sử đã bị loại; so với 57,4% là so công bằng trong cùng nhóm hộ.
- **Cách tính CV (hệ số biến thiên)**, tại mỗi cutoff, cho từng hộ:
  1. Lấy mọi ngày hộ có đi chợ từ đầu dữ liệu đến hết ngày cutoff (toàn bộ lịch sử); nhiều chuyến trong cùng một ngày tính là một ngày.
  2. Tính khoảng cách (số ngày) giữa hai ngày đi chợ liên tiếp.
  3. CV = độ lệch chuẩn của các khoảng cách / trung bình của các khoảng cách. CV càng nhỏ càng đều; CV = 0 là đều tuyệt đối.
  4. Chỉ tính hộ có ít nhất 5 khoảng cách (6 ngày đi chợ), ít hơn thì CV không ổn định nên không đưa vào hình.
  - Ví dụ hộ đều: đi ngày 1, 8, 15, 22, 29, 36 → khoảng cách 7, 7, 7, 7, 7 → trung bình 7, độ lệch chuẩn 0 → **CV = 0**.
  - Ví dụ hộ thất thường: đi ngày 1, 3, 20, 22, 40, 42 → khoảng cách 2, 17, 2, 18, 2 → trung bình 8,2, độ lệch chuẩn 8,5 → **CV ≈ 1,04** (> 0,85 nên thuộc nhóm thất thường).
  - Dùng CV thay vì độ lệch chuẩn vì CV đã chia cho khoảng cách trung bình: hộ đi mỗi tuần lệch 3 ngày và hộ đi mỗi tháng lệch 3 ngày không đều như nhau.
- **Nếu bị hỏi 994 / 1.263 hộ (và 2.257 / 243 hộ trên pie) là gì**: số hộ trung bình mỗi cutoff trong 43 cutoff train; tỷ lệ quay lại của mỗi cột cũng tính riêng từng cutoff rồi lấy trung bình.
- **Nếu bị hỏi vì sao ngưỡng 0,85**: gộp hai tầng 'đều đặn' (CV ≤ 0,65) và 'trung gian' (0,65–0,85) thành một nhóm để hai nhóm có số hộ gần tương đương (44% / 56%); mô hình dùng CV liên tục chứ không dùng ngưỡng này.
- **Chuyển**: "Ngoài nhịp đi chợ, còn những tín hiệu bổ trợ."

### 07. Tín hiệu từ category
- **Mục tiêu**: số ngành hàng (category) thêm thông tin, kể cả khi đã biết frequency.
- **Nói**: "Category ở đây là số ngành hàng khác nhau hộ đã mua trên toàn bộ lịch sử trước cutoff; dữ liệu có 44 ngành. Em chia làm ba mức theo cùng một ngưỡng cho mọi hộ: ít là từ 8 ngành trở xuống, vừa là 9–12 ngành, nhiều là từ 13 ngành trở lên. Hộ đi nhiều chuyến thường cũng mua nhiều ngành, nên em so trong cùng 5 nhóm frequency như slide 5. Ở mọi nhóm, mua nhiều ngành hơn đều quay lại nhiều hơn, ví dụ nhóm 23–40 chuyến tăng từ 48,5% lên 58,1%. Vậy category là tín hiệu bổ trợ, không chỉ là bản sao của frequency."
- **Chỉ vào**: các đường đều đi lên từ trái sang phải; đường 23–40 chuyến (đủ cả ba mức).
- **Nếu bị hỏi ngưỡng 8 và 12 ngành lấy từ đâu**: là tam phân vị của số ngành hàng trên toàn bộ mẫu train, nên ba mức có số mẫu gần tương đương (khoảng 34% / 39% / 27%; không chia đúng một phần ba được vì nhiều mẫu có cùng số ngành). Cùng một ngưỡng cho mọi nhóm frequency để "ít / vừa / nhiều" có nghĩa giống nhau ở mọi đường.
- **Nếu bị hỏi sao đường 1–11 chuyến thiếu điểm "nhiều ngành" và đường ≥ 73 chuyến thiếu điểm "ít ngành"**: hai ô đó có quá ít hộ (khoảng 2 và 16 hộ mỗi cutoff, dưới ngưỡng 20 hộ) nên bị ẩn vì tỷ lệ không đáng tin. Hộ đi ít hiếm khi kịp mua tới 13 ngành, hộ đi rất nhiều thì hiếm khi chỉ mua từ 8 ngành trở xuống.
- **Nếu bị hỏi có phải chỉ do đi nhiều không**: khi so chặt hơn, trong cùng 10 nhóm frequency, hoặc cùng frequency và recency (25 nhóm), nhóm mua nhiều ngành vẫn quay lại cao hơn nhóm mua ít ngành khoảng 6–8 điểm % (tính trên tập train).
- **Nếu bị hỏi mô hình có dùng tín hiệu này không**: có đặc trưng số ngành hàng (`dept_breadth_30d`, `dept_breadth_90d`, `dept_breadth_365d`), nhưng mô hình dùng rất ít: khi đã có các đặc trưng về nhịp đi chợ, số ngành hàng gần như không thêm thông tin (kiểm tra bằng ALE và SHAP trên tập kiểm định, tác động chỉ khoảng ±0,1 điểm %). Tức là tín hiệu có thật ở EDA nhưng phần lớn trùng với các tín hiệu khác.
- **Nếu bị hỏi sao không còn chi tiêu**: chi tiêu (monetary) đã trình bày ở slide 5 và chỉ là tín hiệu phụ khi đã biết recency và frequency. Mô hình vẫn có các đặc trưng chi tiêu.
- **Nếu bị hỏi mỗi điểm tính thế nào**: tại mỗi cutoff trong 43 cutoff train, tính tỷ lệ có mua trong 7 ngày sau cutoff của các hộ trong ô, rồi lấy trung bình qua các cutoff.
- **Chuyển**: "Nhưng có tín hiệu nhìn thì mạnh mà dễ hiểu nhầm."

### 08. Tín hiệu từ campaign
- **Mục tiêu**: hộ nhận campaign quay lại nhiều hơn là do siêu thị chọn sẵn khách tốt, không phải do campaign.
- **Nói (cặp cột trái)**: "Nếu so hai nhóm hộ khác nhau, hộ đang nhận campaign quay lại 74,6%, còn hộ không nhận chỉ 48,7%. Nhìn qua thì campaign rất hiệu quả. Nhưng đây là hai nhóm khách khác nhau: siêu thị thường gửi campaign cho khách vốn đã tốt."
- **Nói (cặp cột phải)**: "Để bỏ yếu tố khách tốt sẵn, em so mỗi hộ với chính nó: cùng một hộ, lúc đang nhận và lúc không nhận campaign. Hai tỷ lệ gần như bằng nhau, 70,9% và 72,4%. Vậy khác biệt ở bên trái đến từ việc ai được chọn nhận campaign, chứ không phải campaign làm khách quay lại. Em vẫn dùng campaign làm đặc trưng vì nó cho biết hộ thuộc nhóm khách nào, nhưng không kết luận campaign hiệu quả."
- **Chỉ vào**: khoảng cách lớn ở cặp cột trái, rồi hai cột gần bằng nhau ở cặp cột phải.
- **Nếu bị hỏi sao cột xám bên phải (72,4%) cao hơn hẳn cột xám bên trái (48,7%)**: cặp bên phải chỉ gồm 1.331 hộ từng nhận campaign, vốn là khách tốt, nên tỷ lệ của họ cao ở cả hai trạng thái. Điểm cần nhìn là hai cột trong cùng một cặp, không phải so giữa hai cặp.
- **Nếu bị hỏi "so cùng một hộ với chính nó" tính thế nào**: với mỗi hộ có cả cutoff đang nhận và cutoff không nhận, tính tỷ lệ quay lại ở từng trạng thái rồi lấy trung bình qua các hộ. Mọi đặc điểm cố định của hộ (thu nhập, thói quen, mức trung thành) tự triệt tiêu.
- **Nếu bị hỏi có tính đến mùa vụ không**: có kiểm tra thêm, trừ cả phần tăng giảm chung của mọi hộ ở từng cutoff (hiệu ứng cố định hộ và cutoff): lúc đang nhận campaign vẫn thấp hơn khoảng 3,0 điểm, khoảng tin cậy 95% từ −4,0 đến −2,1 điểm (bootstrap theo hộ). Không có dấu hiệu campaign làm khách quay lại nhiều hơn.
- **Nếu bị hỏi vậy campaign làm khách đi ít hơn à**: không kết luận được. Một cách giải thích có thể là siêu thị hay gửi campaign cho hộ đang có dấu hiệu đi ít đi để giữ chân; dữ liệu không cho biết siêu thị chọn hộ theo tiêu chí nào.
- **Nếu bị hỏi có chứng minh campaign vô dụng không**: không. Đây là dữ liệu quan sát, không phải thí nghiệm A/B. Cách so này loại được nhiễu cố định theo hộ nhưng không loại được việc siêu thị chọn thời điểm gửi dựa trên hành vi gần đây. Muốn đo đúng tác động cần nhóm đối chứng ngẫu nhiên.
- **Nếu bị hỏi trước, trong và sau campaign thì sao**: em đã so trong cùng mức đi chợ, theo 4 tuần trước khi campaign bắt đầu, trong thời gian chạy và 4 tuần sau khi kết thúc, với hộ không nhận campaign nào cùng thời gian. Ở nhóm đi vừa (6–15 chuyến trong 90 ngày): hộ nhận 60,9% → 62,1% → 61,0%, hộ không nhận 48,9% → 49,4% → 49,3%. Khoảng cách đã có từ trước và gần như không đổi trong campaign, cùng kết luận.
- **Nếu bị hỏi "đang nhận" tính thế nào**: có ít nhất một campaign đang chạy tại ngày cutoff; nhãn là có mua trong 7 ngày sau đó; tính trên 43 cutoff train.
- **Chuyển**: "Cuối cùng là thông tin nhân khẩu học bị thiếu."

### 09. Tín hiệu từ demographic
- **Mục tiêu**: vì sao giữ hộ thiếu thông tin demographic và gán UNKNOWN.
- **Nói**: "68% số hộ không khai báo demographic. Nhóm này quay lại chỉ 41,8%, so với 76,3% ở hộ có khai báo. Có thể nghĩ là do hộ không khai báo đi ít hơn, nên em so trong cùng 5 nhóm frequency như slide 5: ở nhóm nào hộ không khai báo cũng thấp hơn, từ 10,4 đến 22,3 điểm. Tức là việc thiếu thông tin tự nó mang tín hiệu. Nếu xóa đi thì mất 68% số hộ, còn điền bù thì làm mất tín hiệu này. Vì vậy em giữ lại và gán thành nhóm riêng UNKNOWN."
- **Chỉ vào**: cặp cột "Tất cả hộ", rồi năm cặp cột bên phải: cột xám (không khai báo) luôn thấp hơn cột xanh (có khai báo).
- **Nếu bị hỏi số hộ mỗi nhóm**: trung bình mỗi cutoff, hộ có khai báo / không khai báo: nhóm 1–11 chuyến 36 / 463 hộ, 11–23 chuyến 83 / 416, 23–40 chuyến 148 / 351, 40–73 chuyến 243 / 257, ≥ 73 chuyến 290 / 209. Hộ có khai báo tập trung ở nhóm đi nhiều, nên so thẳng "tất cả hộ" sẽ phóng đại chênh lệch; so trong cùng nhóm frequency mới công bằng.
- **Nếu bị hỏi vì sao chênh lệch nhỏ dần ở nhóm đi nhiều**: hộ đi rất nhiều thì tỷ lệ quay lại đã cao sẵn (trên 80%), còn ít chỗ để khác biệt; nhưng khoảng cách vẫn trên 10 điểm.
- **Nếu bị hỏi mỗi cột tính thế nào**: chỉ hộ đã có ít nhất một chuyến trước cutoff; tại mỗi cutoff trong 43 cutoff train tính tỷ lệ có mua trong 7 ngày sau cutoff, rồi lấy trung bình qua các cutoff.
- **Chuyển**: "Tổng hợp lại những gì EDA cho thấy."

### 10. Tổng kết EDA và hướng tiếp cận
- **Mục tiêu**: nối EDA sang mô hình.
- **Nói**: đọc lướt 4 ý ở thẻ trái (bài toán, nhịp đi chợ, tín hiệu bổ trợ, tín hiệu dễ hiểu nhầm). Sau đó: "Cách đơn giản nhất dựa trên phát hiện mạnh nhất là tra bảng theo số chuyến. Nó dễ giải thích, nhưng chỉ dùng một tín hiệu: hai hộ cùng số chuyến luôn nhận cùng một điểm, dù một hộ vừa ghé hôm qua và hộ kia đã vắng nhiều tuần. Vì vậy em giữ nó làm **mốc so sánh**, rồi dùng học máy kết hợp nhiều tín hiệu."
- **Lưu ý khi nói**: đặc trưng đến từ EDA **và** kinh nghiệm bán lẻ, không chỉ từ những gì vừa trình bày.
- **Chuyển**: "Sang phần mô hình. Bước đầu tiên là biến các phát hiện từ EDA thành đặc trưng."

---

## Phần mô hình

### 11. Xây dựng các đặc trưng cho bài toán
- **Mục tiêu**: có 254 đặc trưng chia 8 nhóm.
- **Nói**: "Em xây dựng 254 đặc trưng chia 8 nhóm, phần lớn về nhịp đi chợ: tần suất, độ đều, lịch sử quay lại của chính hộ. Dòng thứ hai của mỗi nhóm là các đặc trưng mới rút trực tiếp từ EDA, ví dụ CV số chuyến mỗi tuần hay số ngày đi chợ chia cho số ngày từ lần ghé cuối. Nhiều đặc trưng là cùng một chỉ số tính ở nhiều khoảng thời gian, nên sau khi có baseline em sẽ lọc bớt."
- **Không cần đọc tên biến**; chỉ nêu 1–2 ví dụ và tổng 254.
- **Chuyển**: "Trước khi dùng các đặc trưng này, em đặt một mốc so sánh đơn giản: baseline tra bảng số chuyến, để biết mô hình học máy phải vượt mức nào."

### 12. Xây dựng baseline cho bài toán
- **Mục tiêu**: người nghe hiểu baseline được xây thế nào, vì sao dựa trên số chuyến 60 ngày, và đó là mốc mô hình phải vượt.
- **Nói (cách xây dựng, không có trên slide, nói miệng)**: "Baseline là một bảng tra, xây trong ba bước. Thứ nhất, đếm số chuyến của mỗi hộ trong 60 ngày trước cutoff; hộ từ 40 chuyến trở lên gộp chung một nhóm vì rất ít hộ. Thứ hai, trên tập train, với mỗi số chuyến em tính tỷ lệ hộ quay lại trong 7 ngày. Thứ ba, khi cần dự đoán một hộ, chỉ việc tra số chuyến của hộ đó và lấy tỷ lệ tương ứng làm xác suất."
- **Nói (vì sao chọn, theo biểu đồ rồi đọc kết luận)**: "Vì sao lại là số chuyến? Ở EDA, khi tách riêng từng tín hiệu ra để kiểm tra, em thấy tín hiệu từ frequency khá nổi bật, và một bảng tra theo số chuyến thì ai cũng hiểu được. Còn đếm số chuyến trong bao lâu: em tính và so sánh các đặc trưng frequency với nhiều khoảng thời gian khác nhau trên tập validation, như trên biểu đồ. Cửa sổ ngắn như 14 ngày quá nhiễu, cửa sổ dài như 365 ngày hay toàn bộ lịch sử lại lẫn hành vi cũ; 60 và 90 ngày tốt nhất, 60 ngày nhỉnh hơn một chút nên em chọn 60."
- **Nói (chốt)**: "Bảng tra này đạt ROC-AUC 0,826 trên validation, trong khi đoán cùng một tỷ lệ cho mọi hộ chỉ được 0,5. Đây là mốc khá cao, mô hình học máy phải vượt rõ mới đáng dùng."
- **Nếu bị hỏi "tách riêng từng tín hiệu" là thế nào**: dùng riêng từng thước đo để xếp hạng hộ, không huấn luyện mô hình, rồi tính ROC-AUC trên tập train: frequency 0,772, recency 0,747, monetary 0,524 (0,5 là đoán ngẫu nhiên), như đã nói ở slide 5.
- **Chỉ vào**: điểm 14 ngày thấp, đỉnh ở 60–90 ngày, rồi đi xuống ở 365 ngày và toàn bộ lịch sử.
- **Lưu ý khi nói**: trục dọc bắt đầu từ 0,5, mức đoán ngẫu nhiên; mọi cách đếm đều vượt xa mức này, chênh lệch giữa các cửa sổ chỉ khoảng 0,04 ROC-AUC.
- **Giải thích ROC-AUC nếu người nghe không quen**: "ROC-AUC là xác suất mô hình xếp một hộ có mua cao hơn một hộ không mua; 0,5 là đoán mò, 1 là hoàn hảo."
- **Nếu bị hỏi số trong bảng tính thế nào**: với mỗi cửa sổ, xếp hạng các hộ ở 14 cutoff validation theo số chuyến trong cửa sổ đó rồi tính ROC-AUC. Bảng tra giữ nguyên thứ tự của số chuyến (càng nhiều chuyến tỷ lệ càng cao), nên con số này bằng ROC-AUC của bảng tra; ở 60 ngày là 0,8263, đúng bằng baseline. Không dùng tập test cho việc chọn này.
- **Nếu bị hỏi sao EDA dùng toàn bộ lịch sử mà baseline lại dùng 60 ngày**: EDA dùng toàn bộ lịch sử để mô tả hộ đó là khách thế nào. Baseline chỉ được dùng một con số để đoán 7 ngày tới, nên cần con số vừa nói hộ đi nhiều hay ít, vừa phản ánh hộ có còn đang đi hay không. Số chuyến 60 ngày làm được cả hai: hộ đã bỏ đi sẽ có số chuyến 60 ngày thấp dù lịch sử dài. Trên validation, toàn bộ lịch sử chỉ đạt 0,788, còn 60 ngày đạt 0,826. Mô hình học máy sau đó dùng cả hai loại đặc trưng.
- **Nếu bị hỏi 60 và 90 ngày gần bằng nhau sao không chọn 90**: chênh rất nhỏ (0,8263 so với 0,8258), chọn cái nào kết luận cũng như nhau; em chọn cửa sổ cao hơn trên validation.
- **Nếu bị hỏi đã thử quy tắc đơn giản nào khác chưa**: có, trên validation: đoán cùng một tỷ lệ cho mọi hộ 0,500; "tuần trước có mua thì tuần này mua" 0,695; quy tắc theo nhịp riêng của hộ (so số ngày từ lần mua cuối với khoảng cách thường lệ) 0,660; bảng tra số chuyến 60 ngày 0,826, mạnh nhất nên được chọn làm baseline.
- **Nếu bị hỏi sẽ so những mô hình nào**: baseline tra bảng, Hồi quy Logistic (mô hình tuyến tính) và LightGBM (ghép nhiều cây quyết định, học được quy luật kết hợp). Chọn mô hình theo ROC-AUC; Lift ở 10% điểm cao nhất chỉ để tham khảo vì tối đa khoảng 1,87 lần (tỷ lệ mua khoảng 53%) nên các mô hình gần như ngang nhau.
- **Chuyển**: "Để vượt mốc này, em dùng 254 đặc trưng vừa xây dựng. Nhưng trước hết phải lọc bớt, vậy lọc như thế nào?"

### 13. Kiểm tra tương quan và chọn lọc đặc trưng
- **Mục tiêu**: lọc 254 → 186 mà không mất điểm.
- **Nói**: "Em lọc hai bước, chỉ trên tập huấn luyện. Bỏ 2 đặc trưng gần như không đổi, và với mỗi cặp gần trùng (tương quan Spearman trên 0,95), giữ đặc trưng liên quan với nhãn mạnh hơn. Bên phải là ví dụ: số chuyến 60, 90, 120 ngày gần như trùng với số chuyến có trọng số gần đây, nên chỉ giữ một. Còn 186 đặc trưng, và điểm trên tập kiểm định không đổi."
- **Chỉ vào**: phần cam (bị bỏ) ở nhóm Frequency & recency; ô đậm ở bản đồ tương quan.
- **Chuyển**: "Với 186 đặc trưng này, em tinh chỉnh và chọn mô hình trên tập validation."

### 14. Tinh chỉnh và đánh giá mô hình trên tập validation
- **Mục tiêu**: cho thấy mọi lựa chọn đều đưa ra trên tập validation, tập test chưa dùng tới, và thứ hạng mô hình ổn định trong giai đoạn này.
- **Nói (bảng trái)**: "Toàn bộ các lựa chọn của em đều đưa ra trên tập validation: chọn baseline, lọc đặc trưng từ 254 còn 186, tinh chỉnh tham số cho Logistic và LightGBM, và cuối cùng chọn mô hình. Tập test chưa được dùng cho bất kỳ lựa chọn nào."
- **Nói (biểu đồ phải)**: "Để xem các lựa chọn có phụ thuộc vào một thời điểm không, em làm lại ở 4 thời điểm trong giai đoạn validation, mỗi lần chỉ học bằng dữ liệu trước đó. Ở cả 4 lần, thứ hạng luôn là LightGBM, rồi Logistic, rồi baseline."
- **Chỉ vào**: năm dòng trong bảng; ba đường song song, đường xanh dương luôn ở trên, đường xanh lá luôn ở dưới.
- **Nếu bị hỏi kết quả từng bước trên validation**: chọn baseline: bảng tra 60 ngày 0,826, hơn các quy tắc đơn giản khác (tỷ lệ chung 0,500, "tuần trước có mua" 0,695, quy tắc theo nhịp riêng 0,660). Lọc 254 → 186 đặc trưng: LightGBM tham số mặc định giữ nguyên 0,8419, Logistic 0,8393 → 0,8394. Tinh chỉnh Logistic (6 giá trị C): 0,8394–0,8397. Tinh chỉnh LightGBM (32 cấu hình): 0,8418–0,8428. Chọn mô hình: LightGBM 0,8428, Logistic 0,8397, chênh 0,003. Tinh chỉnh chỉ làm điểm thay đổi rất ít, nên kết quả không phụ thuộc vào một cấu hình cụ thể.
- **Nếu bị hỏi số trung bình 4 thời điểm**: LightGBM 0,8456, Logistic 0,8425, baseline 0,8277. LightGBM hơn Logistic ở cả 4 lần, nhưng chênh lệch có ý nghĩa thống kê ở 3/4 lần.
- **Nếu bị hỏi bốn thời điểm này có phải kiểm chứng độc lập không**: không. Bốn thời điểm (508, 536, 564, 592) nằm trong giai đoạn validation, cũng là giai đoạn dùng để chọn mô hình, nên chỉ cho thấy thứ hạng ổn định theo thời gian. Kiểm chứng độc lập là tập test ở slide sau.
- **Nếu bị hỏi mô hình cuối có học lại trên train + validation không**: không, mô hình cuối học trên train và dùng validation để dừng sớm (early stopping).
- **Chuyển**: "Các lựa chọn đã chốt, giờ em chấm lần cuối trên tập test, phần dữ liệu chưa dùng cho bất kỳ quyết định nào."

### 15. So sánh kết quả trên tập test
- **Mục tiêu**: kết quả cuối.
- **Nói**: "Trên 16 cutoff cuối mà mô hình chưa từng thấy, LightGBM đạt 0,836, Logistic 0,834, bảng tra 0,822. LightGBM hơn bảng tra 0,014 và hơn Logistic 0,002, cả hai chênh lệch đều có ý nghĩa thống kê. Em chọn LightGBM vì trên tập validation nó hơn Logistic 0,003, và kết quả trên tập kiểm tra cùng chiều. Lift ở 10% điểm cao nhất gần như ngang nhau (1,81 / 1,81 / 1,79 lần, mức tối đa 1,87), nên ROC-AUC là chỉ số phân biệt các mô hình."
- **Nói thật**: khoảng cách với Logistic nhỏ; điểm mạnh của LightGBM là **thắng nhất quán**, như đã thấy ở slide 15.
- **Chuyển**: "Ngoài xếp hạng đúng, xác suất mô hình đưa ra có tin được không?"

### 16. Kiểm tra độ chính xác của xác suất dự đoán
- **Mục tiêu**: xác suất dùng được để lập kế hoạch.
- **Nói**: "Mỗi ô so xác suất một cách dự đoán đưa ra với tỷ lệ hộ thật sự mua, trên 10 nhóm điểm của tập kiểm tra. Cả ba đường đều nằm sát đường chéo: mô hình nói 80% thì khoảng 80% hộ thật sự mua. Nhờ vậy có thể dùng xác suất để dự báo số khách kỳ vọng, và nhân với mức chi dự kiến của từng hộ để ước tính doanh thu."
- **Nói thật**: xác suất sát thực tế không phải lợi thế riêng của học máy; baseline còn lệch ít nhất (ECE 0,63%, so với LightGBM 1,16% và Logistic 1,24%), vì nó chính là tỷ lệ mua thật của từng nhóm số chuyến. Lợi thế của học máy nằm ở khả năng xếp hạng.
- **Nếu bị hỏi chi phí tính toán, học máy có đáng phức tạp hơn không**: đo trên train và validation, máy 16 nhân CPU. Baseline chỉ cần đếm số chuyến: dựng đặc trưng 0,008 giây mỗi cutoff, train gần như tức thì. Logistic và LightGBM phải dựng đủ 254 đặc trưng, khoảng 1,85 giây mỗi cutoff; train mất 5,4 và 15,3 giây. Ở quy mô 2.500 hộ, chi phí tính toán không quyết định; cái giá thật là phải duy trì pipeline nhiều đặc trưng. Nếu chỉ cần chọn top 10% thì bảng tra gần như đủ; nếu cần xếp hạng toàn bộ khách hay dùng xác suất để dự báo thì học máy đáng dùng hơn.
- **Chuyển**: "Vậy mô hình dựa vào điều gì để dự đoán?"

### 17. Mức độ đóng góp của từng đặc trưng vào dự đoán
- **Mục tiêu**: giải thích mô hình, nối lại với EDA.
- **Nói**: "Biểu đồ SHAP cho biết mỗi đặc trưng đẩy dự đoán lên hay xuống. Mỗi chấm là một hộ tại một cutoff, màu đỏ là giá trị cao, xanh là thấp; nằm bên phải nghĩa là làm tăng khả năng quay lại. Đứng đầu là số chuyến gần đây: đỏ nằm hẳn bên phải, đi nhiều gần đây thì dễ quay lại. Hai đặc trưng mới từ EDA lọt top 8. CV số chuyến mỗi tuần thì ngược lại: đỏ nằm bên trái, đi càng thất thường càng ít quay lại, đúng như slide 6."
- **Cần nói rõ khi chỉ vào trục**: `decayed_trips_hl30` = số chuyến gần đây có trọng số; `shopdays_x_recency_90d` (hạng 4) = số ngày đi chợ chia số ngày từ lần ghé cuối; `cv_weekly_trips_12w` (hạng 8) = độ thất thường số chuyến mỗi tuần.
- **Chuyển**: "Em cũng muốn nói rõ những giới hạn của bài."

---

## Phần kết

### 18. Hạn chế và hướng phát triển
- **Nói**: "Có ba hạn chế. Một là mô hình dự đoán ai sẽ mua, chưa đo được ưu đãi làm khách mua thêm bao nhiêu. Hai là chuyến chỉ đổ xăng vẫn tính là một lần mua, nhưng chỉ chiếm 1,9% số nhãn có mua nên ảnh hưởng nhỏ. Ba là 0,836 tính cả những hộ đã ngừng mua lâu, vốn dễ đoán; nếu chỉ tính hộ còn hoạt động trong 60 ngày thì còn 0,811. Hướng tiếp theo: thử nghiệm A/B, chấm điểm hằng tuần và học lại khi điểm giảm, và bổ sung dữ liệu ngoài giao dịch để vượt mức trần khoảng 0,84."

### 19. Tổng kết
- **Nói**: đọc 4 con số, mỗi số một câu:
  - "0,836 trên tập kiểm tra và 0,8456 qua 4 thời điểm backtest, hơn rõ baseline";
  - "Lift 1,81 lần ở 10% hộ điểm cao nhất, gần mức tối đa 1,87";
  - "giữ 186 trên 254 đặc trưng, nhịp đi chợ là yếu tố quyết định";
  - "nhóm điểm cao nhất 97,0% mua so với 8,9% ở nhóm thấp nhất, đủ để phân loại khách và ưu tiên".

  Kết thúc: "Em xin cảm ơn, mời thầy cô và các bạn đặt câu hỏi."

---

## Câu hỏi dễ gặp và cách trả lời

**"Hơn Logistic có 0,002, sao không dùng Logistic cho đơn giản?"**
Trên tập kiểm định LightGBM đã hơn Logistic 0,003, và kết quả trên tập kiểm tra cùng chiều. Quan trọng hơn, LightGBM có ROC-AUC cao hơn Logistic ở **cả 4/4 thời điểm** backtest (chênh lệch có ý nghĩa thống kê ở 3/4; riêng T = 508 chỉ hơn 0,0006). Logistic vẫn là phương án dự phòng tốt nếu cần mô hình rất dễ giải thích.

**"Ý nghĩa thống kê kiểm định bằng cách nào?"**
Paired bootstrap 1.000 lần trên 40.000 dòng của tập kiểm tra. Nói thật: một hộ xuất hiện ở 16 cutoff nên bootstrap theo dòng hơi lạc quan. Backtest 4/4 là bằng chứng bổ sung.

**"Vì sao điểm kiểm tra (0,836) thấp hơn backtest (0,8456)?"**
Hai con số đo ở hai giai đoạn khác nhau. 4 thời điểm backtest đều nằm trước giai đoạn test: 508–564 đạt khoảng 0,85, riêng 592 chỉ 0,829. Mọi mô hình, kể cả Logistic, cũng lên xuống theo thời điểm như vậy.

**"Vì sao backtest chỉ có 4 thời điểm?"**
Để giai đoạn test (cutoff 599–704) không được dùng để học trong bất kỳ lần backtest nào. Đổi lại, 4 thời điểm này nằm trong giai đoạn validation nên không phải bằng chứng trên dữ liệu hoàn toàn mới.

**"Mô hình có bị overfit không?"**
Có overfit nhẹ: LightGBM đạt 0,859 trên tập huấn luyện so với 0,843 trên tập kiểm định. Nhưng không gây hại, vì trên dữ liệu mới nó không thua một cấu hình cây đơn giản hơn (khoảng cách chỉ 0,005). Cũng không underfit: tăng độ phức tạp hay số đặc trưng đều không làm điểm kiểm định tăng.

**"Có rò rỉ dữ liệu tương lai không?"**
Không. Đặc trưng chỉ dùng dữ liệu đến hết ngày cutoff, chia theo thời gian, bước lọc chỉ dùng tập huấn luyện, và có test tự động kiểm tra: cắt bỏ dữ liệu sau cutoff thì cả 254 đặc trưng không đổi.

**"Vì sao không bỏ chuyến chỉ đổ xăng?"**
Đổ xăng cũng là một lần khách quay lại. Ảnh hưởng nhỏ: chỉ 1,9% số nhãn có mua, bỏ đi thì tỷ lệ nhãn từ 52,8% còn khoảng 51,8%. Nếu bài toán chỉ quan tâm chuyến mua thực phẩm thì có thể định nghĩa lại nhãn.

**"Tại sao lại có tới 254 đặc trưng?"**
Phần lớn là cùng một chỉ số ở nhiều khoảng thời gian (7, 14, 30… 365 ngày), vì chưa biết trước khoảng nào tốt nhất. Bước lọc bỏ phần gần trùng còn 186, và điểm không đổi.
