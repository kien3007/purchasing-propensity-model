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

### 01. Dữ liệu và bài toán dự đoán
- **Mục tiêu**: hiểu dữ liệu có gì và nhãn là gì.
- **Nói**: "Dữ liệu gồm 2,6 triệu dòng giao dịch của 2.500 hộ trong 711 ngày, chia thành 8 bảng. Ở mỗi thời điểm gọi là cutoff, em hỏi: hộ này có quay lại mua trong H ngày tới không? Có mua thì nhãn bằng 1. Chọn H bằng bao nhiêu em sẽ trình bày ở slide 3."
- **Chỉ vào**: ô định nghĩa nhãn; danh sách bảng, nhấn vào `transaction_data` là bảng chính.
- **Chuyển**: "Trước khi phân tích, em kiểm tra chất lượng dữ liệu."

### 02. Làm sạch dữ liệu
- **Mục tiêu**: dữ liệu sạch, gần như không mất gì.
- **Nói**: "Có ba vấn đề. Một là 942 chuyến mua hàng có tổng tiền âm hoặc bằng 0, tức hoàn tiền hay hủy đơn, em bỏ, chỉ 0,34%. Hai là 5.164 dòng phiếu giảm giá bị trùng y hệt, em bỏ bản trùng. Ba là 68% số hộ không có thông tin nhân khẩu học: em **không bỏ** mà gán nhãn UNKNOWN, lý do sẽ trình bày ở slide 9. Các giá trị lớn bất thường em kiểm tra và giữ lại, riêng số lượng rất lớn đến từ trạm xăng thì đánh dấu riêng."
- **Chỉ vào**: ba thẻ trên cùng; dòng "Số lượng mỗi chuyến mua hàng" có nhãn "Đánh dấu".
- **Chuyển**: "Dữ liệu đã sạch. Bước đầu tiên là đặt bài toán cho đúng."

---

## Phần khám phá dữ liệu (EDA)

### 03. Lựa chọn cutoff và cửa sổ dự đoán
- **Mục tiêu**: vì sao cutoff bắt đầu từ ngày 200 và vì sao dự đoán trong 7 ngày.
- **Nói (hình trái)**: "Ở những tuần đầu, nhiều hộ chưa gia nhập dữ liệu, nên nếu đặt cutoff ở tuần 1–5 thì chỉ 11,8% hộ có mua. Đây là do thiếu dữ liệu, không phải hành vi thật. Tỷ lệ chỉ ổn định từ khoảng tuần 20, nên em đặt cutoff từ ngày 200 để mọi hộ đều đủ lịch sử."
- **Nói (hình phải)**: "Cửa sổ càng dài thì càng nhiều hộ có mua, nhãn bị lệch về một phía. Với 7 ngày, 52,8% hộ quay lại, gần 50/50 nên dễ phân biệt khách, và ổn định qua các cutoff (lệch khoảng ±1,6%). 7 ngày cũng trọn một tuần, đủ cả ngày thường và cuối tuần, khớp với nhịp ra quyết định khuyến mãi hằng tuần."
- **Chỉ vào**: bên trái, đoạn đường tỷ lệ tăng dần rồi đi ngang và vạch cam ngày 200; bên phải, điểm 7 ngày trên đường cong.
- **Chuyển**: "Với cutoff từ ngày 200 và cửa sổ 7 ngày, em dựng dữ liệu như sau."

### 04. Cách dựng dữ liệu
- **Mục tiêu**: chia theo thời gian, không rò rỉ tương lai.
- **Nói**: "Mỗi mẫu là một hộ tại một cutoff. Đặc trưng chỉ dùng dữ liệu đến hết ngày cutoff, nhãn dùng 7 ngày sau đó. Em chia theo thời gian chứ không xáo ngẫu nhiên: 43 cutoff đầu để huấn luyện, 14 cutoff tiếp theo để kiểm định và chọn mô hình, 16 cutoff cuối để kiểm tra. Các cutoff cách nhau đúng 7 ngày nên mỗi ngày chỉ làm nhãn một lần, không chồng lên nhau."
- **Chỉ vào**: hộp trên cùng (lịch sử → đặc trưng, 7 ngày sau → đáp án); ba dải huấn luyện, kiểm định, kiểm tra.
- **Chuyển**: "Với các cutoff đó, em xem ở mỗi lần cần dự đoán, hộ đi chợ thường xuyên đến đâu."

### 05. Tần suất mạnh hơn độ trễ, và không phải hộ nào cũng có đủ lịch sử
- **Mục tiêu**: số lần đi chợ quan trọng hơn lần ghé gần nhất; nhưng khoảng 1/3 số lần dự đoán là hộ đi ít (≤ 5 chuyến mua hàng trong 90 ngày).
- **Nói (dải cột phía trên)**: "Trước hết, ở mỗi lần cần dự đoán, hộ đi bao nhiêu chuyến mua hàng trong 90 ngày trước cutoff? 8,4% số lần hộ không đi chuyến nào, 25,5% đi từ 1 đến 5 chuyến, cộng lại khoảng một phần ba."
- **Nói (bản đồ nhiệt)**: "Hai thông tin trực giác nhất là hộ đi chợ thường xuyên đến đâu (tần suất) và lần cuối ghé cách đây bao lâu (độ trễ). Bảng này cho thấy tần suất mạnh hơn: khách đi từ 16 lần trở lên, dù đã nghỉ 2–4 tuần, vẫn quay lại 53,6%. Còn khách ít đi, dù vừa ghé 0–3 ngày trước, cũng chỉ 32,5%. Vì khoảng một phần ba số lần rơi vào hai cột đi ít, nơi tỷ lệ quay lại đều dưới mức trung bình, mô hình cần thêm tín hiệu ngoài số chuyến như độ đều đặn, chi tiêu, nhân khẩu học."
- **Chỉ vào**: hai cột cam phía trên (thẳng hàng với hai cột 0 và 1–5 chuyến); hai ô có viền đậm trên bản đồ nhiệt.
- **Nếu bị hỏi khách quen chiếm bao nhiêu lưu lượng**: trong ngày 201–501, 36,2% hộ đi từ 50 chuyến trở lên tạo 73,7% số chuyến; 25,9% hộ đi từ 15 chuyến trở xuống chỉ tạo 3,8%.
- **Chuyển**: "Không chỉ đi nhiều hay ít, mà đi đều hay không cũng quan trọng."

### 06. Hộ đi chợ thất thường quay lại ít hơn
- **Mục tiêu**: độ đều đặn là tín hiệu riêng.
- **Nói**: "Em đo độ đều bằng hệ số biến thiên (CV) của khoảng cách giữa các ngày đi chợ, chỉ tính hộ có ít nhất 5 khoảng cách, và chia làm hai nhóm theo ngưỡng CV = 0,85 để hai nhóm có số hộ tương đương. Hộ đi chợ bình thường quay lại 66,5%, hộ thất thường chỉ 50,1%. Và nhóm thất thường chiếm tới 56%, nên đây là tín hiệu đáng đưa vào mô hình."
- **Chỉ vào**: cột nhóm thất thường so với đường trung bình 57,4%.
- **Chuyển**: "Ngoài nhịp đi chợ, còn những tín hiệu bổ trợ."

### 07. Cùng tần suất: chi nhiều, mua rộng quay lại nhiều hơn
- **Mục tiêu**: chi tiêu và độ rộng ngành hàng thêm thông tin, kể cả khi đã biết tần suất.
- **Nói**: "Chi nhiều thường đi kèm đi nhiều, nên em so trong **cùng mức đi chợ** để tách ra. Ví dụ ở nhóm đi vừa (6–15 chuyến), chi nhiều đẩy tỷ lệ quay lại từ 42% lên 65%, mua nhiều ngành từ 45% lên 63%. Vậy đây là tín hiệu bổ trợ thật, không chỉ là bản sao của tần suất."
- **Chuyển**: "Nhưng có tín hiệu nhìn thì mạnh mà dễ hiểu nhầm."

### 08. Chiến dịch: trước, trong và sau
- **Mục tiêu**: chênh lệch giữa hộ nhận và không nhận chiến dịch có sẵn từ trước, không do chiến dịch tạo ra.
- **Nói**: "Nhìn qua thì hộ nhận chiến dịch quay lại nhiều hơn hẳn, nhưng siêu thị có thể đã chọn sẵn khách tốt để gửi. Để tách ra, em so trong **cùng mức đi chợ** và theo **ba giai đoạn**: 4 tuần trước khi bắt đầu, trong thời gian chạy và 4 tuần sau khi kết thúc, với nhóm đối chứng là hộ không nhận chiến dịch nào cùng thời gian. Kết quả: ngay cả khi cùng mức đi chợ, hộ nhận chiến dịch đã quay lại nhiều hơn **từ trước** khi chiến dịch bắt đầu. Trong chiến dịch, mức thay đổi so với hộ không nhận chỉ khoảng 0–1 điểm ở nhóm đi vừa và đi nhiều. Nên em dùng thông tin chiến dịch để **dự đoán**, chứ không kết luận ưu đãi làm khách quay lại."
- **Chỉ vào**: ô "Đi vừa" (60,9 → 62,1 → 61,0 so với 48,9 → 49,4 → 49,3): khoảng cách đã có ở cột "Trước" và gần như không đổi.
- **Nếu bị hỏi về nhóm đi ít** (41,5 → 37,0): chỉ có 115 lượt hộ nhận chiến dịch, quá ít để kết luận.
- **Chuyển**: "Cuối cùng là thông tin nhân khẩu học bị thiếu."

### 09. Thiếu nhân khẩu học là một tín hiệu
- **Mục tiêu**: vì sao giữ hộ thiếu thông tin và gán UNKNOWN.
- **Nói**: "68% số hộ không khai báo nhân khẩu học. Nhóm này quay lại chỉ 41,7%, so với 76,3% ở hộ có khai báo, và vẫn thấp hơn 6,9–16,3 điểm khi so cùng mức đi chợ. Tức là việc thiếu thông tin tự nó mang tín hiệu. Nếu xóa đi thì mất 68% số hộ, còn điền bù thì làm mất tín hiệu này. Vì vậy em giữ lại và gán thành nhóm riêng UNKNOWN."
- **Chuyển**: "Tổng hợp lại những gì EDA cho thấy."

### 10. Tổng kết EDA và hướng tiếp cận
- **Mục tiêu**: nối EDA sang mô hình.
- **Nói**: đọc lướt 4 ý ở thẻ trái (bài toán, nhịp đi chợ, tín hiệu bổ trợ, tín hiệu dễ hiểu nhầm). Sau đó: "Cách đơn giản nhất dựa trên phát hiện mạnh nhất là tra bảng theo số chuyến. Nó dễ giải thích, nhưng chỉ dùng một tín hiệu: hai hộ cùng số chuyến luôn nhận cùng một điểm, dù một hộ vừa ghé hôm qua và hộ kia đã vắng nhiều tuần. Vì vậy em giữ nó làm **mốc so sánh**, rồi dùng học máy kết hợp nhiều tín hiệu."
- **Lưu ý khi nói**: đặc trưng đến từ EDA **và** kinh nghiệm bán lẻ, không chỉ từ những gì vừa trình bày.
- **Chuyển**: "Sang phần mô hình. Trước hết em giới thiệu các cách dự đoán sẽ so sánh và cách chấm điểm."

---

## Phần mô hình

### 11. Các mô hình và chỉ số đánh giá
- **Mục tiêu**: người nghe biết sẽ so những cách dự đoán nào, và bằng những chỉ số nào.
- **Nói**: "Em so ba cách dự đoán, từ đơn giản đến phức tạp: bảng tra số chuyến làm baseline, Hồi quy Logistic và LightGBM. Để đánh giá, em dùng hai chỉ số. ROC-AUC đo khả năng xếp hạng, và là chỉ số dùng để chọn mô hình. Lift đo hiệu quả khi chỉ nhắm 10% khách có điểm cao nhất."
- **Lưu ý khi nói**: Lift tối đa chỉ khoảng 1,87 lần vì tỷ lệ mua khoảng 53%, nên các mô hình sẽ có Lift rất gần nhau; chỉ ROC-AUC phân biệt được các mô hình.
- **Chuyển**: "Bắt đầu từ cách đơn giản nhất: baseline tra bảng số chuyến, để biết mô hình học máy phải vượt mức nào."

### 12. Xây dựng baseline
- **Mục tiêu**: đặt mốc cần vượt.
- **Nói**: "Baseline là bảng tra: với mỗi số chuyến trong 60 ngày qua, tra tỷ lệ mua của các hộ cùng số chuyến trên tập huấn luyện. Đường xanh cho thấy càng đi nhiều thì càng dễ quay lại. Trên tập kiểm định, bảng tra đạt ROC-AUC 0,826, trong khi đoán cùng một tỷ lệ cho mọi hộ chỉ được 0,5. Đây là mốc khá cao, mô hình học máy phải vượt rõ mới đáng dùng."
- **Giải thích ROC-AUC nếu người nghe không quen**: "ROC-AUC là xác suất mô hình xếp một hộ có mua cao hơn một hộ không mua; 0,5 là đoán mò, 1 là hoàn hảo."
- **Chuyển**: "Để vượt mốc này, em xây dựng nhiều đặc trưng."

### 13. Xây dựng các đặc trưng
- **Mục tiêu**: có 254 đặc trưng chia 8 nhóm.
- **Nói**: "Em xây dựng 254 đặc trưng chia 8 nhóm, phần lớn về nhịp đi chợ: tần suất, độ đều, lịch sử quay lại của chính hộ. Dòng thứ hai của mỗi nhóm là các đặc trưng mới rút trực tiếp từ EDA, ví dụ CV số chuyến mỗi tuần hay số ngày đi chợ chia cho số ngày từ lần ghé cuối. Nhiều đặc trưng là cùng một chỉ số tính ở nhiều khoảng thời gian, nên bước sau sẽ lọc."
- **Không cần đọc tên biến**; chỉ nêu 1–2 ví dụ và tổng 254.
- **Chuyển**: "Vậy lọc như thế nào?"

### 14. Chọn đặc trưng
- **Mục tiêu**: lọc 254 → 186 mà không mất điểm.
- **Nói**: "Em lọc hai bước, chỉ trên tập huấn luyện. Bỏ 2 đặc trưng gần như không đổi, và với mỗi cặp gần trùng (tương quan Spearman trên 0,95), giữ đặc trưng liên quan với nhãn mạnh hơn. Bên phải là ví dụ: số chuyến 60, 90, 120 ngày gần như trùng với số chuyến có trọng số gần đây, nên chỉ giữ một. Còn 186 đặc trưng, và điểm trên tập kiểm định không đổi."
- **Chỉ vào**: phần cam (bị bỏ) ở nhóm Frequency & recency; ô đậm ở bản đồ tương quan.
- **Chuyển**: "Trước khi mở tập kiểm tra, em kiểm tra xem cách làm có ổn định qua nhiều thời điểm không."

### 15. Kiểm tra kết quả qua 4 thời điểm
- **Mục tiêu**: cách làm ổn định qua nhiều thời điểm, trước khi mở tập kiểm tra.
- **Nói**: "Em làm lại toàn bộ ở 4 thời điểm đều nằm trước giai đoạn test, mỗi lần chỉ học bằng dữ liệu quá khứ. LightGBM đạt trung bình 0,8456 và hơn Logistic ở cả 4 lần, cả hai luôn hơn bảng tra. Vậy kết quả không phải do may mắn ở một thời điểm."
- **Chỉ vào**: ba đường song song, đường xanh luôn ở trên.
- **Lưu ý khi nói**: backtest không dùng để chọn mô hình; quy tắc chọn vẫn là ROC-AUC trên validation.
- **Chuyển**: "Cách làm đã ổn định, giờ em chấm lần cuối trên tập kiểm tra."

### 16. So sánh trên tập kiểm tra
- **Mục tiêu**: kết quả cuối.
- **Nói**: "Trên 16 cutoff cuối mà mô hình chưa từng thấy, LightGBM đạt 0,836, Logistic 0,834, bảng tra 0,822. LightGBM hơn bảng tra 0,014 và hơn Logistic 0,002, cả hai chênh lệch đều có ý nghĩa thống kê. Em chọn LightGBM vì trên tập validation nó hơn Logistic 0,003, và kết quả trên tập kiểm tra cùng chiều. Lift ở 10% điểm cao nhất gần như ngang nhau (1,81 / 1,81 / 1,79 lần, mức tối đa 1,87), nên ROC-AUC là chỉ số phân biệt các mô hình."
- **Nói thật**: khoảng cách với Logistic nhỏ; điểm mạnh của LightGBM là **thắng nhất quán**, như đã thấy ở slide 15.
- **Chuyển**: "Ngoài xếp hạng đúng, xác suất mô hình đưa ra có tin được không?"

### 17. Xác suất dự đoán có đáng tin không?
- **Mục tiêu**: xác suất dùng được để lập kế hoạch.
- **Nói**: "Mỗi ô so xác suất một cách dự đoán đưa ra với tỷ lệ hộ thật sự mua, trên 10 nhóm điểm của tập kiểm tra. Cả ba đường đều nằm sát đường chéo: mô hình nói 80% thì khoảng 80% hộ thật sự mua. Nhờ vậy có thể dùng xác suất để dự báo số khách kỳ vọng, và nhân với mức chi dự kiến của từng hộ để ước tính doanh thu."
- **Nói thật**: xác suất sát thực tế không phải lợi thế riêng của học máy; baseline còn lệch ít nhất (ECE 0,63%, so với LightGBM 1,16% và Logistic 1,24%), vì nó chính là tỷ lệ mua thật của từng nhóm số chuyến. Lợi thế của học máy nằm ở khả năng xếp hạng.
- **Chuyển**: "Điểm và xác suất của ba cách đều gần nhau, vậy chi phí tính toán thì sao?"

### 18. So sánh chi phí tính toán
- **Mục tiêu**: học máy tốn hơn nhiều lần nhưng ở quy mô này vẫn rẻ; cái giá thật là độ phức tạp vận hành.
- **Nói**: "Em đo trên tập train và validation, máy 16 nhân CPU. Baseline chỉ cần đếm số chuyến 60 ngày: dựng đặc trưng 0,008 giây mỗi cutoff, train gần như tức thì. Logistic và LightGBM phải dựng đủ 254 đặc trưng, khoảng 1,85 giây mỗi cutoff; train mất 5,4 và 15,3 giây. Điểm ROC-AUC trên validation thì chỉ chênh 0,8263, 0,8397 và 0,8428. Ở quy mô 2.500 hộ, kể cả LightGBM cũng chỉ vài giây, nên chi phí tính toán không quyết định. Cái giá thật là phải duy trì pipeline 254 đặc trưng. Nếu chỉ cần chọn top 10% thì bảng tra gần như đủ; nếu cần xếp hạng toàn bộ khách hay dùng xác suất để dự báo thì học máy đáng dùng hơn."
- **Lưu ý khi nói**: số đo trên validation, không phải test; đo lại sẽ hơi khác.
- **Chuyển**: "Vậy mô hình dựa vào điều gì để dự đoán?"

### 19. Điều gì quyết định khả năng quay lại?
- **Mục tiêu**: giải thích mô hình, nối lại với EDA.
- **Nói**: "Biểu đồ SHAP cho biết mỗi đặc trưng đẩy dự đoán lên hay xuống. Mỗi chấm là một hộ tại một cutoff, màu đỏ là giá trị cao, xanh là thấp; nằm bên phải nghĩa là làm tăng khả năng quay lại. Đứng đầu là số chuyến gần đây: đỏ nằm hẳn bên phải, đi nhiều gần đây thì dễ quay lại. Hai đặc trưng mới từ EDA lọt top 8. CV số chuyến mỗi tuần thì ngược lại: đỏ nằm bên trái, đi càng thất thường càng ít quay lại, đúng như slide 6."
- **Cần nói rõ khi chỉ vào trục**: `decayed_trips_hl30` = số chuyến gần đây có trọng số; `shopdays_x_recency_90d` (hạng 4) = số ngày đi chợ chia số ngày từ lần ghé cuối; `cv_weekly_trips_12w` (hạng 8) = độ thất thường số chuyến mỗi tuần.
- **Chuyển**: "Em cũng muốn nói rõ những giới hạn của bài."

---

## Phần kết

### 20. Hạn chế và hướng phát triển
- **Nói**: "Có ba hạn chế. Một là mô hình dự đoán ai sẽ mua, chưa đo được ưu đãi làm khách mua thêm bao nhiêu. Hai là chuyến chỉ đổ xăng vẫn tính là một lần mua, nhưng chỉ chiếm 1,9% số nhãn có mua nên ảnh hưởng nhỏ. Ba là 0,836 tính cả những hộ đã ngừng mua lâu, vốn dễ đoán; nếu chỉ tính hộ còn hoạt động trong 60 ngày thì còn 0,811. Hướng tiếp theo: thử nghiệm A/B, chấm điểm hằng tuần và học lại khi điểm giảm, và bổ sung dữ liệu ngoài giao dịch để vượt mức trần khoảng 0,84."

### 21. Tổng kết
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
