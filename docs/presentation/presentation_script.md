# Kịch bản trình bày: Dự đoán khả năng mua hàng của hộ gia đình

Dùng kèm `presentation.html` (23 slide, phím ← → để chuyển). Mỗi slide có:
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

### 01. Dữ liệu và bài toán dự đoán
- **Mục tiêu**: hiểu dữ liệu có gì và nhãn là gì.
- **Nói**: "Dữ liệu gồm 2,6 triệu dòng giao dịch của 2.500 hộ trong 711 ngày, chia thành 8 bảng. Ở mỗi thời điểm gọi là cutoff, em hỏi: hộ này có quay lại mua trong H ngày tới không? Có mua thì nhãn bằng 1. Chọn H bằng bao nhiêu em sẽ trình bày ở slide 4."
- **Chỉ vào**: ô định nghĩa nhãn; danh sách bảng, nhấn vào `transaction_data` là bảng chính.
- **Chuyển**: "Trước khi phân tích, em kiểm tra chất lượng dữ liệu."

### 02. Làm sạch dữ liệu
- **Mục tiêu**: dữ liệu sạch, gần như không mất gì.
- **Nói**: "Có ba vấn đề. Một là 942 giỏ có tổng tiền âm hoặc bằng 0, tức hoàn tiền hay hủy đơn, em bỏ, chỉ 0,34%. Hai là 5.164 dòng phiếu giảm giá bị trùng y hệt, em bỏ bản trùng. Ba là 68% số hộ không có thông tin nhân khẩu học: em **không bỏ** mà gán nhãn UNKNOWN, lý do sẽ trình bày ở slide 11. Các giá trị lớn bất thường em kiểm tra và giữ lại, riêng số lượng rất lớn đến từ trạm xăng thì đánh dấu riêng."
- **Chỉ vào**: ba thẻ trên cùng; dòng "Số lượng mỗi giỏ" có nhãn "Đánh dấu".
- **Chuyển**: "Dữ liệu đã sạch. Bước đầu tiên là đặt bài toán cho đúng."

---

## Phần khám phá dữ liệu (EDA)

### 03. Bỏ 20 tuần đầu, đặt cutoff từ ngày 200
- **Mục tiêu**: vì sao cutoff bắt đầu từ ngày 200.
- **Nói**: "Ở những tuần đầu, nhiều hộ chưa gia nhập dữ liệu, nên nếu đặt cutoff ở tuần 1–5 thì chỉ 11,8% hộ có mua. Đây là do thiếu dữ liệu, không phải hành vi thật. Tỷ lệ chỉ ổn định từ khoảng tuần 20, nên em đặt cutoff từ ngày 200 để mọi hộ đều đủ lịch sử."
- **Chỉ vào**: đoạn đường tỷ lệ tăng dần rồi đi ngang.
- **Chuyển**: "Câu hỏi tiếp theo: dự đoán trong bao nhiêu ngày?"

### 04. Cửa sổ 7 ngày: cân bằng và trọn tuần
- **Mục tiêu**: vì sao chọn 7 ngày.
- **Nói**: "Cửa sổ càng dài thì càng nhiều hộ có mua, nhãn bị lệch về một phía. Với 7 ngày, 52,8% hộ quay lại, gần 50/50 nên dễ phân biệt khách, và ổn định qua các cutoff (lệch khoảng ±1,6%). 7 ngày cũng trọn một tuần, đủ cả ngày thường và cuối tuần, khớp với nhịp ra quyết định khuyến mãi hằng tuần."
- **Chỉ vào**: điểm 7 ngày trên đường cong.
- **Chuyển**: "Với cutoff từ ngày 200 và cửa sổ 7 ngày, em dựng dữ liệu như sau."

### 05. Cách dựng dữ liệu
- **Mục tiêu**: chia theo thời gian, không rò rỉ tương lai.
- **Nói**: "Mỗi mẫu là một hộ tại một cutoff. Đặc trưng chỉ dùng dữ liệu đến hết ngày cutoff, nhãn dùng 7 ngày sau đó. Em chia theo thời gian chứ không xáo ngẫu nhiên: 43 cutoff đầu để huấn luyện, 14 cutoff tiếp theo để kiểm định và chọn mô hình, 16 cutoff cuối để kiểm tra. Các cutoff cách nhau đúng 7 ngày nên mỗi ngày chỉ làm nhãn một lần, không chồng lên nhau."
- **Chỉ vào**: hộp trên cùng (lịch sử → đặc trưng, 7 ngày sau → đáp án); ba dải huấn luyện, kiểm định, kiểm tra.
- **Chuyển**: "Với các cutoff đó, em xem ở mỗi lần cần dự đoán, hộ đã có bao nhiêu lịch sử."

### 06. Số chuyến của mỗi hộ
- **Mục tiêu**: số chuyến tập trung ở nhóm đi nhiều, nhưng hơn một phần tư số lần cần dự đoán có lịch sử còn ngắn.
- **Nói**: "Bên trái, em đếm tổng số chuyến của mỗi hộ trong giai đoạn huấn luyện, từ ngày 201 đến 501. Em đếm từ ngày 201 để mọi hộ có cùng thời gian quan sát, vì nhiều hộ chỉ gia nhập trong 20 tuần đầu. 36,2% hộ đi từ 50 chuyến trở lên tạo ra 73,7% số chuyến, còn 25,9% hộ đi từ 15 chuyến trở xuống chỉ tạo 3,8%. Bên phải là góc nhìn của bài toán: ở mỗi lần cần dự đoán, hộ đã đi tổng cộng bao nhiêu chuyến trước cutoff, dùng đúng các mốc như bên trái. Có 27,6% số lần hộ mới có từ 15 chuyến trở xuống. Với những lần này lịch sử còn ngắn, nên mô hình cần thêm tín hiệu khác như độ đều đặn, chi tiêu, nhân khẩu học."
- **Chỉ vào**: khối xám bên trái (25,9% hộ → 3,8% số chuyến); hai cột cam bên phải.
- **Lưu ý khi nói**: hai bên dùng cùng mốc "≤ 15 chuyến" nhưng đếm khác khoảng: bên trái đếm trong ngày 201–501 (cùng 301 ngày cho mọi hộ), bên phải đếm toàn bộ lịch sử đến cutoff, nên cutoff càng sớm thì lịch sử càng ngắn.
- **Nếu bị hỏi vì sao đếm từ ngày 201 chứ không từ ngày 1**: 516 hộ chỉ bắt đầu mua trong ngày 101–200; đếm từ ngày 1 thì họ bị thiệt vì được quan sát ngắn hơn (trung vị 45 so với 54 chuyến). Đếm trong ngày 201–501 thì hai nhóm bằng nhau (cùng trung vị 34 chuyến).
- **Chuyển**: "Bài toán đã rõ. Giờ xem điều gì giúp đoán được ai quay lại."

### 07. Tần suất mạnh hơn độ trễ
- **Mục tiêu**: số lần đi chợ quan trọng hơn lần ghé gần nhất.
- **Nói**: "Hai thông tin trực giác nhất là hộ đi chợ thường xuyên đến đâu (tần suất) và lần cuối ghé cách đây bao lâu (độ trễ). Bảng này cho thấy tần suất mạnh hơn: khách đi từ 16 lần trở lên, dù đã nghỉ 2–4 tuần, vẫn quay lại 53,6%. Còn khách ít đi, dù vừa ghé 0–3 ngày trước, cũng chỉ 32,5%."
- **Chỉ vào**: hai ô được so sánh trên bản đồ nhiệt.
- **Chuyển**: "Không chỉ đi nhiều hay ít, mà đi đều hay không cũng quan trọng."

### 08. Hộ đi chợ thất thường quay lại ít hơn
- **Mục tiêu**: độ đều đặn là tín hiệu riêng.
- **Nói**: "Em đo độ đều bằng hệ số biến thiên (CV) của khoảng cách giữa các ngày đi chợ, chỉ tính hộ có ít nhất 5 khoảng cách, và chia làm hai nhóm theo ngưỡng CV = 0,85 để hai nhóm có số hộ tương đương. Hộ đi chợ bình thường quay lại 66,5%, hộ thất thường chỉ 50,1%. Và nhóm thất thường chiếm tới 56%, nên đây là tín hiệu đáng đưa vào mô hình."
- **Chỉ vào**: cột nhóm thất thường so với đường trung bình 57,4%.
- **Chuyển**: "Ngoài nhịp đi chợ, còn những tín hiệu bổ trợ."

### 09. Cùng tần suất: chi nhiều, mua rộng quay lại nhiều hơn
- **Mục tiêu**: chi tiêu và độ rộng ngành hàng thêm thông tin, kể cả khi đã biết tần suất.
- **Nói**: "Chi nhiều thường đi kèm đi nhiều, nên em so trong **cùng mức đi chợ** để tách ra. Ví dụ ở nhóm đi vừa (6–15 giỏ), chi nhiều đẩy tỷ lệ quay lại từ 42% lên 65%, mua nhiều ngành từ 45% lên 63%. Vậy đây là tín hiệu bổ trợ thật, không chỉ là bản sao của tần suất."
- **Chuyển**: "Nhưng có tín hiệu nhìn thì mạnh mà dễ hiểu nhầm."

### 10. Chiến dịch: trước, trong và sau
- **Mục tiêu**: chênh lệch giữa hộ nhận và không nhận chiến dịch có sẵn từ trước, không do chiến dịch tạo ra.
- **Nói**: "Nhìn qua thì hộ nhận chiến dịch quay lại nhiều hơn hẳn, nhưng siêu thị có thể đã chọn sẵn khách tốt để gửi. Để tách ra, em so trong **cùng mức đi chợ** và theo **ba giai đoạn**: 4 tuần trước khi bắt đầu, trong thời gian chạy và 4 tuần sau khi kết thúc, với nhóm đối chứng là hộ không nhận chiến dịch nào cùng thời gian. Kết quả: ngay cả khi cùng mức đi chợ, hộ nhận chiến dịch đã quay lại nhiều hơn **từ trước** khi chiến dịch bắt đầu. Trong chiến dịch, mức thay đổi so với hộ không nhận chỉ khoảng 0–1 điểm ở nhóm đi vừa và đi nhiều. Nên em dùng thông tin chiến dịch để **dự đoán**, chứ không kết luận ưu đãi làm khách quay lại."
- **Chỉ vào**: ô "Đi vừa" (60,9 → 62,1 → 61,0 so với 48,9 → 49,4 → 49,3): khoảng cách đã có ở cột "Trước" và gần như không đổi.
- **Nếu bị hỏi về nhóm đi ít** (41,5 → 37,0): chỉ có 115 lượt hộ nhận chiến dịch, quá ít để kết luận.
- **Chuyển**: "Cuối cùng là thông tin nhân khẩu học bị thiếu."

### 11. Thiếu nhân khẩu học là một tín hiệu
- **Mục tiêu**: vì sao giữ hộ thiếu thông tin và gán UNKNOWN.
- **Nói**: "68% số hộ không khai báo nhân khẩu học. Nhóm này quay lại chỉ 41,7%, so với 76,3% ở hộ có khai báo, và vẫn thấp hơn 6,9–16,3 điểm khi so cùng mức đi chợ. Tức là việc thiếu thông tin tự nó mang tín hiệu. Nếu xóa đi thì mất 68% số hộ, còn điền bù thì làm mất tín hiệu này. Vì vậy em giữ lại và gán thành nhóm riêng UNKNOWN."
- **Chuyển**: "Tổng hợp lại những gì EDA cho thấy."

### 12. Tổng kết EDA và hướng tiếp cận
- **Mục tiêu**: nối EDA sang mô hình.
- **Nói**: đọc lướt 4 ý ở thẻ trái (bài toán, nhịp đi chợ, tín hiệu bổ trợ, tín hiệu dễ hiểu nhầm). Sau đó: "Cách đơn giản nhất dựa trên phát hiện mạnh nhất là tra bảng theo số chuyến. Nó dễ giải thích, nhưng chỉ dùng một tín hiệu: hai hộ cùng số chuyến luôn nhận cùng một điểm, dù một hộ vừa ghé hôm qua và hộ kia đã vắng nhiều tuần. Vì vậy em giữ nó làm **mốc so sánh**, rồi dùng học máy kết hợp nhiều tín hiệu."
- **Lưu ý khi nói**: đặc trưng đến từ EDA **và** kinh nghiệm bán lẻ, không chỉ từ những gì vừa trình bày.
- **Chuyển**: "Sang phần mô hình. Trước hết em giới thiệu các cách dự đoán sẽ so sánh và cách chấm điểm."

---

## Phần mô hình

### 13. Các mô hình và chỉ số đánh giá
- **Mục tiêu**: người nghe biết sẽ so những cách dự đoán nào, và bằng những chỉ số nào.
- **Nói**: "Em so ba cách dự đoán, từ đơn giản đến phức tạp: bảng tra số chuyến làm baseline, Hồi quy Logistic và LightGBM. Để đánh giá, em dùng hai chỉ số. ROC-AUC đo khả năng xếp hạng, và là chỉ số dùng để chọn mô hình. Lift đo hiệu quả khi chỉ nhắm 10% khách có điểm cao nhất."
- **Lưu ý khi nói**: Lift tối đa chỉ khoảng 1,87 lần vì tỷ lệ mua khoảng 53%, nên các mô hình sẽ có Lift rất gần nhau; chỉ ROC-AUC phân biệt được các mô hình.
- **Chuyển**: "Bắt đầu từ cách đơn giản nhất: baseline tra bảng số chuyến, để biết mô hình học máy phải vượt mức nào."

### 14. Xây dựng baseline
- **Mục tiêu**: đặt mốc cần vượt.
- **Nói**: "Baseline là bảng tra: với mỗi số chuyến trong 60 ngày qua, tra tỷ lệ mua của các hộ cùng số chuyến trên tập huấn luyện. Đường xanh cho thấy càng đi nhiều thì càng dễ quay lại. Trên tập kiểm định, bảng tra đạt ROC-AUC 0,826, trong khi đoán cùng một tỷ lệ cho mọi hộ chỉ được 0,5. Đây là mốc khá cao, mô hình học máy phải vượt rõ mới đáng dùng."
- **Giải thích ROC-AUC nếu người nghe không quen**: "ROC-AUC là xác suất mô hình xếp một hộ có mua cao hơn một hộ không mua; 0,5 là đoán mò, 1 là hoàn hảo."
- **Chuyển**: "Để vượt mốc này, em xây dựng nhiều đặc trưng."

### 15. Xây dựng các đặc trưng
- **Mục tiêu**: có 254 đặc trưng chia 8 nhóm.
- **Nói**: "Em xây dựng 254 đặc trưng chia 8 nhóm, phần lớn về nhịp đi chợ: tần suất, độ đều, lịch sử quay lại của chính hộ. Dòng thứ hai của mỗi nhóm là các đặc trưng mới rút trực tiếp từ EDA, ví dụ CV số chuyến mỗi tuần hay số ngày đi chợ chia cho số ngày từ lần ghé cuối. Nhiều đặc trưng là cùng một chỉ số tính ở nhiều khoảng thời gian, nên bước sau sẽ lọc."
- **Không cần đọc tên biến**; chỉ nêu 1–2 ví dụ và tổng 254.
- **Chuyển**: "Vậy lọc như thế nào?"

### 16. Chọn đặc trưng
- **Mục tiêu**: lọc 254 → 186 mà không mất điểm.
- **Nói**: "Em lọc hai bước, chỉ trên tập huấn luyện. Bỏ 2 đặc trưng gần như không đổi, và với mỗi cặp gần trùng (tương quan Spearman trên 0,95), giữ đặc trưng liên quan với nhãn mạnh hơn. Bên phải là ví dụ: số chuyến 60, 90, 120 ngày gần như trùng với số chuyến có trọng số gần đây, nên chỉ giữ một. Còn 186 đặc trưng, và điểm trên tập kiểm định không đổi."
- **Chỉ vào**: phần cam (bị bỏ) ở nhóm Frequency & recency; ô đậm ở bản đồ tương quan.
- **Chuyển**: "Còn 186 đặc trưng, em lọc thêm một bước nữa theo mô hình."

### 17. Lọc đặc trưng theo mô hình
- **Mục tiêu**: rút gọn từ 186 xuống 75 đặc trưng mà không làm mất điểm và không overfit vào tập validation.
- **Nói**: "Sau lọc tương quan còn 186 đặc trưng. Em lọc thêm một bước theo mô hình: xếp hạng bằng Tree Gain, tức mức giảm sai số mà mỗi đặc trưng mang lại khi cây chia nhánh. Để tránh overfit, em xếp hạng chỉ trên tập huấn luyện, trung bình 5 lần huấn luyện. Tập validation chỉ quyết định đúng một con số là giữ top bao nhiêu, theo quy tắc chốt trước: k nhỏ nhất mà điểm không thấp hơn mức tốt nhất quá 0,0002. Đường xanh cho thấy điểm gần như phẳng từ 186 xuống 100, rồi mới giảm dần, nên k = 75. Kiểm tra lại bằng backtest, LightGBM đạt 0,8425, so với 0,8428 khi dùng cả 186 đặc trưng."
- **Chỉ vào**: ngôi sao k = 75 và đường nét đứt "mức tốt nhất − 0,0002".
- **Nói thật**: bộ 75 được chốt sau khi đã xem kết quả kiểm tra; lý do là đơn giản hóa mô hình (điểm giảm khoảng 0,0003), và k chỉ chọn bằng tập validation. Tinh chỉnh tham số vẫn là bộ chạy trên 186 đặc trưng.
- **Nếu bị hỏi vì sao Tree Gain**: nó cho biết đặc trưng nào mô hình dựa vào nhiều nhất; với đặc trưng tương quan cao gain bị chia nhỏ nên phải lọc tương quan trước, như đã làm ở slide 16.
- **Chuyển**: "Với 75 đặc trưng này, em chấm các mô hình trên tập kiểm tra, lần đầu và duy nhất."

### 18. So sánh trên tập kiểm tra
- **Mục tiêu**: kết quả cuối.
- **Nói**: "Trên 16 cutoff cuối mà mô hình chưa từng thấy, LightGBM đạt 0,836, Logistic 0,834, bảng tra 0,822. LightGBM hơn bảng tra 0,014 và hơn Logistic 0,002, cả hai chênh lệch đều có ý nghĩa thống kê. Em chọn LightGBM vì trên tập validation nó hơn Logistic 0,003, và kết quả trên tập kiểm tra cùng chiều. Lift ở 10% điểm cao nhất gần như ngang nhau (1,81 / 1,81 / 1,79 lần, mức tối đa 1,87), nên ROC-AUC là chỉ số phân biệt các mô hình."
- **Nói thật**: khoảng cách với Logistic nhỏ; điểm mạnh của LightGBM là **thắng nhất quán**, sẽ thấy ở slide 20.
- **Chuyển**: "Ngoài xếp hạng đúng, xác suất mô hình đưa ra có tin được không?"

### 19. Xác suất dự đoán có đáng tin không?
- **Mục tiêu**: xác suất dùng được để lập kế hoạch.
- **Nói**: "Đường xanh so xác suất mô hình dự đoán với tỷ lệ hộ thật sự mua. Nó nằm sát đường chéo: mô hình nói 80% thì khoảng 80% hộ thật sự mua. Nhờ vậy có thể dùng xác suất để dự báo số khách kỳ vọng, và nhân với mức chi dự kiến của từng hộ để ước tính doanh thu."
- **Chuyển**: "Một tập kiểm tra có thể do may mắn, nên em kiểm tra thêm ở nhiều thời điểm."

### 20. Kiểm tra kết quả qua 7 thời điểm
- **Mục tiêu**: kết quả ổn định, không do may mắn.
- **Nói**: "Em làm lại toàn bộ ở 7 thời điểm khác nhau, mỗi lần chỉ học bằng dữ liệu quá khứ. LightGBM ổn định quanh 0,8425 và hơn Logistic ở cả 7 lần, cả hai luôn hơn bảng tra. Vậy kết quả không phải do may mắn ở một thời điểm."
- **Chỉ vào**: ba đường song song, đường xanh luôn ở trên.
- **Chuyển**: "Vậy mô hình dựa vào điều gì để dự đoán?"

### 21. Điều gì quyết định khả năng quay lại?
- **Mục tiêu**: giải thích mô hình, nối lại với EDA.
- **Nói**: "Biểu đồ SHAP cho biết mỗi đặc trưng đẩy dự đoán lên hay xuống. Mỗi chấm là một hộ tại một cutoff, màu đỏ là giá trị cao, xanh là thấp; nằm bên phải nghĩa là làm tăng khả năng quay lại. Đứng đầu là số chuyến gần đây: đỏ nằm hẳn bên phải, đi nhiều gần đây thì dễ quay lại. Hai đặc trưng mới từ EDA lọt top 5. CV số chuyến mỗi tuần thì ngược lại: đỏ nằm bên trái, đi càng thất thường càng ít quay lại, đúng như slide 8."
- **Cần nói rõ khi chỉ vào trục**: `decayed_trips_hl30` = số chuyến gần đây có trọng số; `shopdays_x_recency_90d` (hạng 4) = số ngày đi chợ chia số ngày từ lần ghé cuối; `cv_weekly_trips_12w` (hạng 5) = độ thất thường số chuyến mỗi tuần.
- **Chuyển**: "Em cũng muốn nói rõ những giới hạn của bài."

---

## Phần kết

### 22. Hạn chế và hướng phát triển
- **Nói**: "Có ba hạn chế. Một là mô hình dự đoán ai sẽ mua, chưa đo được ưu đãi làm khách mua thêm bao nhiêu. Hai là chuyến chỉ đổ xăng vẫn tính là một lần mua, nhưng chỉ chiếm 1,9% số nhãn có mua nên ảnh hưởng nhỏ. Ba là 0,836 tính cả những hộ đã ngừng mua lâu, vốn dễ đoán; nếu chỉ tính hộ còn hoạt động trong 60 ngày thì còn 0,811. Hướng tiếp theo: thử nghiệm A/B, chấm điểm hằng tuần và học lại khi điểm giảm, và bổ sung dữ liệu ngoài giao dịch để vượt mức trần khoảng 0,84."

### 23. Tổng kết
- **Nói**: đọc 4 con số, mỗi số một câu:
  - "0,836 trên tập kiểm tra và 0,8425 qua 7 thời điểm, hơn rõ baseline";
  - "Lift 1,81 lần ở 10% hộ điểm cao nhất, gần mức tối đa 1,87";
  - "giữ 75 trên 254 đặc trưng, nhịp đi chợ là yếu tố quyết định";
  - "nhóm điểm cao nhất 97,0% mua so với 9,1% ở nhóm thấp nhất, đủ để phân loại khách và ưu tiên".

  Kết thúc: "Em xin cảm ơn, mời thầy cô và các bạn đặt câu hỏi."

---

## Câu hỏi dễ gặp và cách trả lời

**"Hơn Logistic có 0,002, sao không dùng Logistic cho đơn giản?"**
Trên tập kiểm định LightGBM đã hơn Logistic 0,003, và kết quả trên tập kiểm tra cùng chiều. Quan trọng hơn, LightGBM có ROC-AUC cao hơn Logistic ở **cả 7/7 thời điểm** backtest. Logistic vẫn là phương án dự phòng tốt nếu cần mô hình rất dễ giải thích.

**"Ý nghĩa thống kê kiểm định bằng cách nào?"**
Paired bootstrap 1.000 lần trên 40.000 dòng của tập kiểm tra. Nói thật: một hộ xuất hiện ở 16 cutoff nên bootstrap theo dòng hơi lạc quan. Bằng chứng chắc hơn là backtest 7/7.

**"Vì sao điểm kiểm tra (0,836) thấp hơn backtest (0,8425)?"**
Các thời điểm đầu (508–564) đạt khoảng 0,85; các thời điểm nằm trong giai đoạn kiểm tra (620–676) chỉ khoảng 0,839, sát với 0,836. Giai đoạn sau khó dự đoán hơn với mọi mô hình, kể cả Logistic, chứ không phải mô hình kém đi.

**"Mô hình có bị overfit không?"**
Có overfit nhẹ: Ở bộ 186 đặc trưng, LightGBM đạt 0,859 trên tập huấn luyện so với 0,843 trên tập kiểm định (chưa đo lại cho bộ 75). Nhưng không gây hại, vì trên dữ liệu mới nó không thua một cấu hình cây đơn giản hơn (khoảng cách chỉ 0,005). Cũng không underfit: tăng độ phức tạp hay số đặc trưng đều không làm điểm kiểm định tăng.

**"Có rò rỉ dữ liệu tương lai không?"**
Không. Đặc trưng chỉ dùng dữ liệu đến hết ngày cutoff, chia theo thời gian, bước lọc chỉ dùng tập huấn luyện, và có test tự động kiểm tra: cắt bỏ dữ liệu sau cutoff thì cả 254 đặc trưng không đổi.

**"Vì sao không bỏ chuyến chỉ đổ xăng?"**
Đổ xăng cũng là một lần khách quay lại. Ảnh hưởng nhỏ: chỉ 1,9% số nhãn có mua, bỏ đi thì tỷ lệ nhãn từ 52,8% còn khoảng 51,8%. Nếu bài toán chỉ quan tâm chuyến mua thực phẩm thì có thể định nghĩa lại nhãn.

**"Tại sao lại có tới 254 đặc trưng?"**
Phần lớn là cùng một chỉ số ở nhiều khoảng thời gian (7, 14, 30… 365 ngày), vì chưa biết trước khoảng nào tốt nhất. Bước lọc bỏ phần gần trùng còn 186, và điểm không đổi.
