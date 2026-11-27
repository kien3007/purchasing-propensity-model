# Kịch bản trình bày báo cáo khám phá dữ liệu & kiểm toán chất lượng (EDA & Data Quality)
## Bài toán Dự đoán Xác suất Mua hàng Bán lẻ (7 ngày) & Chiến lược Kinh doanh Chuỗi Siêu thị
### Bộ dữ liệu: Dunnhumby — The Complete Journey (2,500 Hộ gia đình panel, 2.59M Giao dịch, 8 Bảng, 711 Ngày)

---

## Cấu trúc tổng thể bài trình bày (Deck Structure & Narrative Arc)

Bài thuyết trình gồm **23 slide** (1 slide tiêu đề + 21 slide nội dung chuẩn hóa đánh số liên tục 1 đến 21 + 1 slide phụ lục), được tổ chức thành **2 Phần rõ rệt**:

1. **Phần 1: Khám phá dữ liệu cho Bài toán Học máy (Slides 1 – 10 | 7.0 phút):**
   - **Slide 1:** Tiêu đề báo cáo & Định hướng tiếp cận 2 phân hệ (ML Track & Business Track).
   - **Slide 2 (Mục 1):** 1. Kiểm toán chất lượng dữ liệu: Quy trình làm sạch & Khóa liên kết 8 bảng.
   - **Slide 3 (Mục 2):** 2. Kiểm toán chuỗi thời gian: Phân biệt tiến trình mở rộng mẫu và tăng trưởng thực tế.
   - **Slide 4 (Mục 3):** 3. Căn cứ thực nghiệm chọn cửa sổ dự đoán 7 ngày: Cân bằng phân hóa và vận hành.
   - **Slide 5 (Mục 4):** 4. Tương tác độ trễ và tần suất: Phân tách thói quen mua sắm của khách hàng.
   - **Slide 6 (Mục 5):** 5. Nhịp mua đều đặn: Tín hiệu bổ trợ quan trọng trong dự đoán khách quay lại.
   - **Slide 7 (Mục 6):** 6. Mức chi tiêu và độ rộng ngành hàng: Tín hiệu bổ trợ trong từng tầng tần suất.
   - **Slide 8 (Mục 7):** 7. Hàng tươi sống: Chỉ báo chu kỳ tiêu dùng ngắn hạn của hộ gia đình.
   - **Slide 9 (Mục 8):** 8. Tác động của chiến dịch tiếp thị và phiếu giảm giá tại thời điểm dự đoán.
   - **Slide 10 (Mục 9):** 9. Cấu trúc mạng lưới cửa hàng và tính đại diện của nhóm thông tin khuyết thiếu.

2. **Phần 2: Khám phá dữ liệu chuyên sâu cho Chiến lược Bán lẻ (Slides 11 – 22 | 8.0 phút):**
   - **Slide 11 (Mục 10):** 10. Phân khúc khách hàng theo giá trị RFM và ma trận chiến lược giữ chân.
   - **Slide 12 (Mục 11):** 11. Mức độ tập trung doanh thu khách hàng: Đường cong Lorenz và hệ số Gini.
   - **Slide 13 (Mục 12):** 12. Quy mô hộ gia đình và số lượng con nhỏ tác động đến sức mua.
   - **Slide 14 (Mục 13):** 13. Ma trận vai trò ngành hàng: Nhóm thu hút khách hàng và nhóm gia tăng giá trị giỏ.
   - **Slide 15 (Mục 14):** 14. Sức mạnh giỏ hàng đa ngành hàng và tiềm năng tăng trưởng từ bán chéo.
   - **Slide 16 (Mục 15):** 15. Phân tích giỏ mua nhiên liệu: Tách biệt giao dịch đổ xăng khỏi giỏ hàng siêu thị.
   - **Slide 17 (Mục 16):** 16. Cơ hội bán chéo sản phẩm vi mô: Những cặp mặt hàng thường xuyên được mua cùng nhau.
   - **Slide 18 (Mục 17):** 17. Tỷ trọng thâm nhập của nhãn hàng riêng theo từng ngành hàng chủ lực.
   - **Slide 19 (Mục 18):** 18. Phân bổ ngân sách chiết khấu: Giảm giá niêm yết tại quầy và phiếu giảm giá gửi riêng.
   - **Slide 20 (Mục 19):** 19. Cấu trúc chiết khấu niêm yết: Tỷ lệ giảm giá tập trung sâu ở các ngành thịt và thủy sản.
   - **Slide 21 (Mục 20):** 20. Tác động của phiếu giảm giá trong cùng hộ gia đình: Xu hướng kích thích giỏ hàng lớn.
   - **Slide 22 (Mục 21):** 21. Nhịp điệu mua sắm theo thời gian và giải pháp tối ưu hóa vận hành thu ngân.

3. **Phụ lục & Q&A Defense (Slide 23 + 5 Câu hỏi phản biện):**
   - **Slide 23 (Phụ lục):** Phụ lục: Phân phối giá trị giỏ hàng thực tế và kỹ thuật biến đổi dữ liệu.
   - **Phần Q&A:** 5 câu hỏi tình huống chuyên sâu về rò rỉ dữ liệu, xử lý `UNKNOWN`, phân tầng Spend/Breadth, giải cứu khách hàng At-Risk, và quy luật Pareto bán lẻ FMCG.

---

## Kịch bản chi tiết từng slide (Slide-by-Slide Script)

### Slide 1: Tiêu đề báo cáo
* **Tiêu đề:** Khám phá dữ liệu (EDA) & kiểm toán chất lượng dữ liệu
* **Phụ đề:** Phân tích thực nghiệm đa chiều cho Bài toán Dự đoán Mua hàng & Chiến lược Bán lẻ
* **Thời lượng:** 30 giây

**Lời thoại trình bày:**
> *"Kính chào quý thầy cô và hội đồng. Hôm nay, nhóm chúng em xin báo cáo kết quả: **Khám phá dữ liệu (EDA) và Kiểm toán chất lượng dữ liệu**, đóng vai trò là nền tảng thực nghiệm khoa học kép: vừa phục vụ trực tiếp cho việc xây dựng **Mô hình học máy dự đoán xác suất mua hàng 7 ngày**, vừa mở rộng thành **Khung phân tích chiến lược bán lẻ chuyên sâu** cho ban điều hành chuỗi siêu thị.
>
> Toàn bộ nghiên cứu được thực hiện trên bộ dữ liệu thực tế Dunnhumby — The Complete Journey gồm 2.500 hộ panel, 2,59 triệu dòng giao dịch trải dài trên 711 ngày quan sát liên tục. Cấu trúc bài báo cáo gồm 2 phần rõ rệt: **Phần 1: Khám phá dữ liệu cho Bài toán Học máy** và **Phần 2: Khám phá dữ liệu chuyên sâu cho Chiến lược Bán lẻ**."*

---

### Slide 2: 1. Kiểm toán chất lượng dữ liệu: Quy trình làm sạch & Khóa liên kết 8 bảng
* **Thời lượng:** 50 giây
* **Trực quan:** Sơ đồ kiến trúc ERD thực tế và bảng phân tích bóc tách làm sạch 8 bảng dữ liệu Dunnhumby.
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Đã loại bỏ 942 hóa đơn lỗi, giữ trọn vẹn 275.542 giỏ hàng và 2.500 hộ gia đình. Dữ liệu chuẩn sạch 100\%, đủ tin cậy để huấn luyện mô hình.

**Lời thoại trình bày:**
> *"Mở đầu ở Mục 1 về Kiểm toán chất lượng dữ liệu, nhìn vào sơ đồ kiến trúc 8 bảng dữ liệu:
> - Nhóm đã thực hiện kiểm toán nghiêm ngặt trên toàn bộ 2,59 triệu dòng giao dịch. Chúng em phát hiện và loại bỏ 942 hóa đơn lỗi (chi tiêu $\le 0$ do khách trả hàng hoặc đổi điểm thưởng). Việc làm sạch này chỉ ảnh hưởng đến đúng 2 nhãn trên 12.500 lượt đánh giá (chỉ chiếm 0,016%), hoàn toàn không gây nhiễu cho mô hình.
> - Sau khi lọc, 275.542 giỏ hàng thương mại hợp lệ và toàn bộ 2.500 hộ gia đình đều được bảo toàn trọn vẹn, không một hộ nào bị loại trừ. Bảng phiếu giảm giá cũng được xử lý sạch hơn 5.000 dòng trùng lặp, đảm bảo độ tin cậy tuyệt đối cho dữ liệu huấn luyện."*

---

### Slide 3: 2. Kiểm toán chuỗi thời gian: Phân biệt tiến trình mở rộng mẫu và tăng trưởng thực tế
* **Thời lượng:** 45 giây
* **Trực quan:** Biểu đồ kết hợp cột và đường thể hiện Số hộ tham gia Panel và Doanh thu qua 102 tuần (`27_panel_onboarding_vs_revenue.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Doanh thu 20 tuần đầu tăng vọt do số hộ hoạt động tăng từ 390 lên 1.322 hộ/tuần, không phải siêu thị lớn mạnh. Cần phân tích theo nhóm gia nhập để đánh giá đúng.

**Lời thoại trình bày:**
> *"Bước sang Mục 2 về Kiểm toán chuỗi thời gian 102 tuần:
> - Doanh thu ở 10 tuần đầu chỉ đạt 22 nghìn USD/tuần với 390 hộ mua hàng, nhưng sau đó tăng mạnh lên 69 nghìn USD (1.156 hộ) ở tuần 11–20 và giữ quanh 87 nghìn USD với 1.322 hộ hoạt động từ tuần 21 trở đi.
> - Đây là phát hiện kiểm toán rất quan trọng: sự tăng vọt này là do dự án Dunnhumby liên tục tuyển thêm hộ gia đình vào mẫu khảo sát, chứ không phải do siêu thị kinh doanh tăng trưởng gấp 4 lần.
> - Nếu không kiểm soát số hộ hoạt động, các phân tích xu hướng sẽ bị bẫy ngộ nhận. Do đó, việc đánh giá bắt buộc phải chia theo từng nhóm hộ cùng thời điểm gia nhập (cohort analysis)."*

---

### Slide 4: 3. Căn cứ thực nghiệm chọn cửa sổ dự đoán 7 ngày: Cân bằng phân hóa và vận hành
* **Thời lượng:** 45 giây
* **Trực quan:** Đồ thị tỷ lệ hộ quay lại theo độ dài cửa sổ nhìn tới, đánh dấu cửa sổ 7 ngày (`01_horizon_selection_curve.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Nhìn 7 ngày có 53,4\% hộ quay lại, gần mức 50/50 nên phân hóa khách rõ nhất, ổn định qua các thời điểm (dao động chỉ $\pm$0,7\%) và khớp nhịp chiến dịch hằng tuần. Nhìn 14 ngày đã có 68,3\% hộ quay lại nên phân hóa kém hơn.

**Lời thoại trình bày:**
> *"Tại Mục 3, để chọn độ dài cửa sổ dự đoán, nhóm đo tỷ lệ hộ quay lại khi nhìn tới từ 1 đến 30 ngày:
> - Cửa sổ 7 ngày có 53,4% hộ quay lại, gần mức 50/50: số hộ mua và không mua gần bằng nhau, nên mô hình có nhiều chỗ nhất để phân biệt hai nhóm. Tỷ lệ này cũng ổn định nhất qua các thời điểm, chỉ dao động khoảng $\pm 0,66\%$.
> - Cửa sổ 14 ngày đã có 68,3% hộ quay lại, và 28 ngày lên tới 80,2%: phần lớn khách đều có nhãn 'mua', nên danh sách khách cần chăm sóc bị loãng.
> - Về vận hành, 7 ngày khớp với nhịp ra quyết định hằng tuần của phòng Marketing: mỗi tuần chấm điểm lại, chọn khách có nguy cơ không quay lại để gửi ưu đãi."*

---

### Slide 5: 4. Tương tác độ trễ và tần suất: Phân tách thói quen mua sắm của khách hàng
* **Thời lượng:** 45 giây
* **Trực quan:** Heatmap 2D phân tách xác suất mua theo tương tác giữa Recency và Frequency (`10_recency_frequency_heatmap.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Khách đi chợ $\ge 16$ lần dù nghỉ 2--4 tuần vẫn có 62,2\% quay lại trong 7 ngày; khách ít đi thì vừa ghé 0--3 ngày trước tỷ lệ cũng chỉ 28,7\%. Cần ưu tiên gọi khách quen về trước.

**Lời thoại trình bày:**
> *"Tại Mục 4, biểu đồ nhiệt 2D thể hiện sự tương tác phi tuyến tính giữa Độ trễ (Recency) và Tần suất (Frequency):
> - Với nhóm khách hàng thân thiết đi chợ từ 16 lần trở lên trong 90 ngày: nếu họ vừa ghé 0–3 ngày trước thì xác suất quay lại trong 7 ngày tới lên tới 89%. Thậm chí khi họ đã nghỉ 15–30 ngày, họ vẫn có 62% khả năng quay lại vì thói quen mua sắm đã hình thành vững chắc.
> - Trái lại, với nhóm khách vãng lai chỉ ghé 1–5 lần: dù vừa ghé siêu thị 0–3 ngày trước, tỷ lệ quay lại trong 7 ngày cũng chỉ khoảng 29%.
> - Điều này chứng minh quán tính thói quen quan trọng hơn nhiều so với việc khách vừa mới ghé hay không, và siêu thị cần can thiệp chăm sóc khách quen ngay khi họ trễ nhịp quá 1 tuần."*

---

### Slide 6: 5. Nhịp mua đều đặn: Tín hiệu bổ trợ quan trọng trong dự đoán khách quay lại
* **Thời lượng:** 45 giây
* **Trực quan:** Biểu đồ so sánh xác suất quay lại P(Y=1) theo 3 nhóm độ đều đặn nhịp mua (`28_interpurchase_regularity_predictive.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Khách đi chợ đều đặn có tỷ lệ quay lại 73,6\%, cao hơn nhóm thất thường (49,3\%) tới 24,3 điểm \%. Cần đưa nhịp mua đều đặn vào mô hình để tăng độ chính xác.

**Lời thoại trình bày:**
> *"Mục 5 khám phá một khía cạnh hành vi mới: **Nhịp mua đều đặn (Regularity)**:
> - Tại mốc Ngày 630, nhóm xét 2.434 hộ có ít nhất 5 khoảng cách giữa các ngày đi chợ, và đo độ đều đặn bằng hệ số biến thiên (CV) của các khoảng cách này:
> - Nhóm có nhịp mua đều đặn ($CV \le 0,65$, 163 hộ) đạt xác suất quay lại **73,6%**, nhóm trung gian 67,8%, còn nhóm thất thường ($CV > 0,85$, 1.678 hộ) chỉ **49,3%**, thấp hơn cả mức cơ sở 53,4% (chênh lệch 24,3 điểm %).
> - Hai hộ gia đình có thể cùng đi chợ 50 lần trong năm, nhưng người đi đều đặn vào một ngày cố định trong tuần sẽ có tính cam kết và độ tin cậy dự báo cao hơn nhiều. Đây là một đặc trưng hành vi giàu giá trị để chuyển giao cho mô hình học máy."*

---

### Slide 7: 6. Mức chi tiêu và độ rộng ngành hàng: Tín hiệu bổ trợ trong từng tầng tần suất
* **Thời lượng:** 45 giây
* **Trực quan:** Biểu đồ phân tầng kiểm soát tần suất, phân tích hiệu ứng của Spend và Breadth (`11_stratified_spend_breadth.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Trong cùng tầng tần suất, mua rộng nhiều ngành (41,5\% lên 60,2\%) và chi tiêu nhiều (41,4\% lên 63,2\%) đều gắn với tỷ lệ quay lại cao hơn. Nên khuyến khích khách mua thêm rau củ, đồ gia dụng.

**Lời thoại trình bày:**
> *"Tại Mục 6, nhóm áp dụng phương pháp phân tầng kiểm soát để tách bạch giá trị của Mức chi tiêu (Spend) và Độ rộng ngành hàng (Breadth):
> - Khi giữ cố định số lần đi chợ ở mức trung bình (6–15 giỏ trong 90 ngày): những hộ mua trải rộng trên ≥ 11 ngành hàng đạt tỷ lệ quay lại 60,2%, so với 41,5% ở hộ chỉ mua 1–4 ngành (chênh lệch 18,7 điểm %).
> - Chi tiêu cũng cho mức chênh tương tự trong cùng tầng: từ 41,4% (dưới 100 USD) lên 63,2% (từ 700 USD).
> - Kết quả cho thấy cả độ rộng ngành và mức chi tiêu đều gắn với sự gắn bó. Tuy nhiên, thí nghiệm ablation sau này cho thấy khi mô hình đã có đủ các biến tần suất và độ trễ, độ rộng ngành không cải thiện thêm độ chính xác dự báo."*

---

### Slide 8: 7. Hàng tươi sống: Chỉ báo chu kỳ tiêu dùng ngắn hạn của hộ gia đình
* **Thời lượng:** 60 giây
* **Trực quan:** Hai phần (`05_p_y1_perishable_recency.png`): (A) 7 nhóm hàng tươi sống và % doanh thu, (B) xác suất mua theo số ngày kể từ lần cuối mua hàng tươi sống.
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Hàng tươi sống (7 nhóm hạn dùng ngắn, kể cả sữa, trứng, bánh mì) chiếm 34,8\% doanh thu. Mua trong 3 ngày qua thì 76,0\% quay lại, quá 30 ngày chỉ còn 18,6\%: lúc cần gửi ưu đãi.

**Lời thoại trình bày:**
> *"Mục 7 trước hết làm rõ thế nào là hàng tươi sống (phần A), rồi xem vai trò của nó (phần B):
> - **Định nghĩa:** hàng tươi sống là hàng có hạn dùng ngắn, từ vài ngày đến khoảng 2 tuần, nên khách phải mua lại thường xuyên. Có 7 nhóm: rau củ quả, thịt tươi, thịt đóng gói, hải sản, đồ nguội và quầy salad, bánh mì và bánh ngọt, và nhóm sữa, phô mai, sữa chua, bơ, trứng.
> - Dữ liệu không có ngành 'sữa' riêng: sữa, trứng và bánh mì nằm lẫn trong ngành tạp hoá (GROCERY), nên nhóm tách chúng ra theo từng loại mặt hàng. Đồ đông lạnh, đồ hộp, đồ khô để được lâu nên không tính. Theo định nghĩa này hàng tươi chiếm 34,8% doanh thu và có trong 64,1% giỏ hàng; định nghĩa được dùng thống nhất cho cả phần phân tích lẫn mô hình.
> - Do nhanh hỏng, thực phẩm tươi sống đóng vai trò như một 'chiếc đồng hồ sinh học' đo nhịp đi chợ của gia đình.
> - Hộ gia đình vừa mua đồ tươi trong vòng 3 ngày gần nhất có tới 76,0% xác suất sẽ tiếp tục đi chợ trong 7 ngày tới. Tỷ lệ này giảm dần còn 42,8% khi đã 15–30 ngày chưa mua, và chỉ còn 18,6% khi quá 30 ngày.
> - Lâu không mua đồ tươi là tín hiệu cảnh báo hộ gia đình đang rời xa siêu thị (dữ liệu không cho biết họ chuyển đi đâu), cần được ưu tiên kích hoạt ưu đãi giữ chân."*

---

### Slide 9: 8. Tác động của chiến dịch tiếp thị và phiếu giảm giá tại thời điểm dự đoán
* **Thời lượng:** 45 giây
* **Trực quan:** Biểu đồ xác suất mua theo trạng thái chiến dịch active và tỷ lệ chuyển đổi đổi coupon (`12_campaign_coupon_combined.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Hộ đang nhận chiến dịch quay lại 72--83\%, không nhận chỉ 44,4\%; nhưng siêu thị vốn chọn khách mua nhiều (151 so với 39 chuyến) nên đây là tương quan. Tỷ lệ đổi phiếu của chiến dịch Loại A (16,0\%) gấp đôi Loại B, C.

**Lời thoại trình bày:**
> *"Tại Mục 8, chúng em phân tích tác động kích hoạt từ các chương trình khuyến mại tại mốc thời điểm dự đoán $t_0$:
> - Những hộ đang có chiến dịch có tỷ lệ quay lại 72–83% (Loại A 72,0%, Loại B 82,5%, Loại C 82,3%), so với 44,4% ở nhóm không nhận được tiếp thị.
> - Cần đọc đúng: hộ được nhắm chiến dịch vốn đã đi chợ 151 lần trong 2 năm, còn hộ không được nhắm chỉ 39 lần. Siêu thị chọn sẵn khách mua nhiều, nên chênh lệch này là tương quan, chưa đo được hiệu quả thật của chiến dịch (cần mô hình uplift hoặc thử nghiệm A/B).
> - Về tỷ lệ đổi phiếu, chiến dịch Loại A đạt 16,0%, gấp đôi Loại B (7,9%) và Loại C (7,7%).
> - Biến chiến dịch được tính tại mốc $t_0$ nên không bị rò rỉ thông tin tương lai."*

---

### Slide 10: 9. Cấu trúc mạng lưới cửa hàng và tính đại diện của nhóm thông tin khuyết thiếu
* **Thời lượng:** 45 giây
* **Trực quan:** Biểu đồ tương quan số cửa hàng ghé thăm và tỷ lệ mua hàng của nhóm `UNKNOWN` (`13_loyalty_demographics_combined.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** 1.699 hộ không khai báo nhân khẩu học quay lại thấp hơn hẳn (41,9\% so với 77,7\%) và đi chợ ít hơn (80 so với 175 chuyến): thiếu thông tin không ngẫu nhiên. Vẫn giữ họ với nhãn UNKNOWN vì chính việc thiếu là một tín hiệu.

**Lời thoại trình bày:**
> *"Khép lại Phần 1 ở Mục 9 với hai phát hiện cấu trúc nền tảng:
> - Thứ nhất, hộ dồn ≥ 80% chi tiêu vào một cửa hàng chính có tỷ lệ quay lại 54,3%, thấp hơn nhóm chi tiêu phân tán ở nhiều cửa hàng (65,5%): khách đi nhiều điểm thường là khách mua sắm nhiều hơn.
> - Thứ hai, nhóm 1.699 hộ không khai báo nhân khẩu học (chiếm 68% panel) có tỷ lệ quay lại chỉ 41,9%, thấp hơn hẳn mức 77,7% của nhóm có khai báo, và đi chợ ít hơn (80 so với 175 chuyến). Như vậy dữ liệu khuyết **không** ngẫu nhiên: hộ ít gắn bó thì ít khai báo.
> - Nhóm vẫn giữ nguyên 2.500 hộ và gắn nhãn `UNKNOWN`: loại bỏ họ sẽ làm mô hình chỉ học hành vi của khách trung thành, còn bản thân việc thiếu thông tin là một tín hiệu dự báo."*

---

### Slide 11: 10. Phân khúc khách hàng theo giá trị RFM và ma trận chiến lược giữ chân
* **Thời lượng:** 50 giây
* **Trực quan:** Hai phần (`22_rfm_customer_segmentation.png`): (A) heatmap RFM: lưới 4 khoảng R × 3 khoảng F (theo đúng các ngưỡng chia nhóm), mỗi ô ghi số hộ, % doanh thu và gồm những nhóm nào, màu càng đậm doanh thu càng lớn; (B) tỷ lệ số hộ và tỷ lệ doanh thu của từng nhóm.
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** 541 hộ VIP (ghé 2 ngày trước, 199 chuyến, 6.926 USD) mang lại 54,3\% doanh thu. 52 hộ từng mua nhiều (108 chuyến, 4.041 USD) nhưng đã vắng khoảng 2 tháng: cần gọi về trước tiên.

**Lời thoại trình bày:**
> *"Mở đầu Phần 2 về Chiến lược Bán lẻ ở Mục 10, nhóm phân khúc 2.500 hộ gia đình theo RFM: R là số ngày từ lần mua cuối (tính đến ngày 711), F là số chuyến đi chợ, M là tổng chi tiêu trong 2 năm. Phần A chia 2.500 hộ thành lưới theo R (cột: 0–14, 15–30, 31–60, trên 60 ngày) và F (hàng: dưới 40, 40–79, từ 80 chuyến); màu ô càng đậm thì doanh thu càng lớn. Riêng ô góc trên bên trái (mới ghé, đi chợ nhiều) có 1.079 hộ nhưng chiếm tới 72,6% doanh thu. Trong cùng một ô, nhóm còn được tách theo M: VIP cần M ≥ 4.500 USD, Nguy cơ rời bỏ cần M ≥ 2.500 USD.
> - **Trụ cột doanh thu — Nhóm VIP (541 hộ, chiếm 21,6% khách hàng):** Đóng góp tới **54,3% tổng doanh thu** toàn chuỗi (4,38 triệu USD). Hộ VIP điển hình vừa ghé 2 ngày trước, đi chợ 199 chuyến và chi 6.926 USD trong 2 năm, giỏ hàng trung bình khoảng 40 USD. Đây là tài sản quý giá nhất cần được chăm sóc đặc quyền qua chương trình khách hàng thân thiết.
> - **Cảnh báo — Nhóm Nguy cơ rời bỏ (At-Risk, 52 hộ):** Hồ sơ F và M gần với VIP (trung vị 108 chuyến, 4.041 USD; tổng 244 nghìn USD trong 2 năm), giỏ hàng rất cao (43,8 USD), nhưng đã vắng trung vị 60 ngày (trung bình 83 ngày). Với chỉ 52 hộ, chi phí gọi điện hoặc gửi ưu đãi riêng là rất nhỏ. Nếu họ quay lại mức mua cũ, mỗi năm siêu thị giữ được khoảng 120 nghìn USD (một nửa của 244 nghìn USD trong 2 năm)."*

---

### Slide 12: 11. Mức độ tập trung doanh thu khách hàng: Đường cong Lorenz và hệ số Gini
* **Thời lượng:** 45 giây
* **Trực quan:** Đường cong Lorenz thực tế (Gini = 0.5028) so sánh với đường bình đẳng tuyệt đối 45° (`19_clv_pareto_distribution.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Bán đồ ăn không có chuyện 20\% khách nuôi cả chợ, mà cần tới 44\% hộ để gom đủ 80\% doanh thu. Chính sách chăm sóc phải phủ rộng thay vì chỉ nhắm số ít.

**Lời thoại trình bày:**
> *"Tại Mục 11, đường cong Lorenz và hệ số Gini mang lại cái nhìn chân thực về đặc thù ngành hàng tiêu dùng nhanh (FMCG):
> - Khác với ngành hàng xa xỉ hay phần mềm B2B nơi 20% khách tạo ra 80% doanh thu, trong siêu thị thực phẩm, Top 20% khách hàng chỉ tạo ra 53,0% doanh thu.
> - Muốn đạt được 80% doanh thu, siêu thị phải giữ chân được tới 44,0% lượng khách hàng (tương đương 1.100 hộ). Hệ số Gini ở mức 0,5028 phản ánh tính phân hóa vừa phải, bởi nhu cầu ăn uống hàng ngày của con người có giới hạn sinh học tự nhiên.
> - Do đó, ban giám đốc không thể chỉ dồn lực cho nhóm trên cùng, mà bắt buộc phải triển khai chính sách giữ chân và kích cầu trên diện rộng."*

---

### Slide 13: 12. Quy mô hộ gia đình và số lượng con nhỏ tác động đến sức mua
* **Thời lượng:** 45 giây
* **Trực quan:** Biểu đồ so sánh AOV và mức chi tiêu hàng năm theo Quy mô hộ gia đình và Số lượng trẻ em (`26_demographics_family_basket_spend.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Nhà đông người ($\ge 5$ người hoặc $\ge 2$ con) giỏ hàng đạt 42 USD, chi tiêu gấp rưỡi người độc thân. Nên phát triển gói sản phẩm cỡ lớn và combo gia đình.

**Lời thoại trình bày:**
> *"Tại Mục 12, cấu trúc nhân khẩu học cho thấy mối tương quan rõ rệt với sức mua:
> - Hộ gia đình đông người ($\ge 5$ thành viên) chi tiêu trung bình gần 6.700 USD/năm, giá trị giỏ hàng đạt 42 USD, cao hơn 50% so với hộ độc thân (chỉ 28 USD/giỏ).
> - Tương tự, những gia đình có từ 2–3 con nhỏ có nhu cầu tiêu dùng rất lớn về sữa tã, bánh kẹo và thực phẩm đóng gói lớn.
> - Đây là phân khúc khách hàng lý tưởng để siêu thị phát triển các gói sản phẩm cỡ đại (family-size packaging), combo tiết kiệm gia đình và dịch vụ giao hàng tận nhà định kỳ."*

---

### Slide 14: 13. Ma trận vai trò ngành hàng: Nhóm thu hút khách hàng và nhóm gia tăng giá trị giỏ
* **Thời lượng:** 45 giây
* **Trực quan:** Ma trận định vị 2 chiều giữa Doanh thu, Độ phủ giỏ hàng và Giá trị chi tiêu mỗi chuyến (`23_department_performance_matrix.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Tạp hóa khô thu hút khách lớn nhất, chiếm 50,8\% doanh thu và 78,1\% giỏ hàng. Cần bố trí lối đi dẫn khách từ quầy đồ khô sang quầy rau thịt và mỹ phẩm lời cao.

**Lời thoại trình bày:**
> *"Mục 13 định vị vai trò chiến lược của từng ngành hàng trong siêu thị:
> - **Quầy Tạp hóa khô (Grocery):** Đóng vai trò 'nam châm' hút khách hàng chính, xuất hiện ở 78,1% tổng số giỏ hàng và mang lại 50,8% doanh thu (hơn 4,1 triệu USD). Khách đến siêu thị trước hết là để mua gạo, gia vị, dầu ăn và đồ tiêu dùng thiết yếu.
> - **Quầy Hóa mỹ phẩm, Dược phẩm và Đồ tươi:** Đóng vai trò gia tăng giá trị giỏ hàng với giá trị chi tiêu mỗi chuyến rất cao và biên lợi nhuận tốt.
> - Siêu thị cần thiết kế luồng di chuyển thông minh: bố trí hàng tạp hóa khô ở phía trong để khách hàng trên đường đi sẽ tiếp cận quầy thực phẩm tươi sống và mỹ phẩm."*

---

### Slide 15: 14. Sức mạnh giỏ hàng đa ngành hàng và tiềm năng tăng trưởng từ bán chéo
* **Thời lượng:** 45 giây
* **Trực quan:** Đồ thị cột AOV giỏ hàng theo số lượng ngành hàng kèm đường tỷ trọng doanh thu tích lũy (`24_basket_category_breadth_aov.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Giỏ mua $\ge 5$ ngành đạt 87 USD, gấp 7 lần giỏ 1 ngành (12 USD) và đem lại 38,0\% doanh thu. Thúc đẩy bán chéo đa ngành là đòn bẩy tăng trưởng mạnh nhất.

**Lời thoại trình bày:**
> *"Tại Mục 14, đòn bẩy tài chính từ việc mở rộng giỏ hàng đa ngành thể hiện rất ấn tượng:
> - Khách hàng ghé siêu thị chỉ mua 1 ngành hàng thì giá trị giỏ bình quân chỉ đạt 12,22 USD. Nhưng khi khách chọn mua hàng từ 5 ngành hàng trở lên, giá trị giỏ vọt lên 87,49 USD — gấp hơn 7 lần.
> - Dù các giỏ hàng từ 5 ngành trở lên chỉ chiếm 12,7% tổng số lượt đi chợ, nhưng lại đóng góp tới 38,0% tổng doanh thu toàn chuỗi.
> - Khuyến khích khách hàng bỏ thêm hàng từ các quầy khác vào giỏ chính là con đường ngắn nhất và hiệu quả nhất để gia tăng doanh số mà không cần tốn chi phí tìm kiếm khách hàng mới."*

---

### Slide 16: 15. Phân tích giỏ mua nhiên liệu: Tách biệt giao dịch đổ xăng khỏi giỏ hàng siêu thị
* **Thời lượng:** 45 giây
* **Trực quan:** Biểu đồ cơ cấu 22.056 giỏ xăng và phân tích so sánh giá trị giỏ hàng khi tách xăng (`29_gas_fuel_basket_distortion.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** 95,8\% giỏ có đổ xăng chỉ mua xăng đơn thuần (24,82 USD), trong khi giỏ thực phẩm 1 ngành chỉ có 8,88 USD. Phải tách riêng xăng để không bóp méo giỏ đi chợ.

**Lời thoại trình bày:**
> *"Sang Mục 15, nhóm đưa ra phát hiện then chốt về trạm xăng KIOSK-GAS:
> - Cần làm rõ: 'Một ngành hàng' hoàn toàn không đồng nghĩa với 'một món đồ'. Trong 22.056 giao dịch có xuất hiện xăng, có tới **95,8% (21.134 giao dịch) là khách chỉ ghé đổ xăng** rồi rời đi ngay.
> - Giá trị trung bình của giỏ chỉ mua xăng là **24,82 USD**. Nếu không tách xăng ra, giá trị thực tế của các giỏ chỉ mua 1 ngành thực phẩm thông thường (vốn chỉ có giá trị **8,88 USD**) sẽ bị thổi phồng lên mức 12,22 USD và làm sai lệch nghiêm trọng đánh giá về tiềm năng bán chéo.
> - Đổ xăng xe và đi chợ thực phẩm là hai mục đích chuyến đi hoàn toàn khác biệt, cần được phân tích thành hai luồng riêng biệt."*

---

### Slide 17: 16. Cơ hội bán chéo sản phẩm vi mô: Những cặp mặt hàng thường xuyên được mua cùng nhau
* **Thời lượng:** 45 giây
* **Trực quan:** Biểu đồ tỷ lệ đính kèm sản phẩm mua kèm và hệ số Lift của các cặp sản phẩm tương hỗ tự nhiên (`30_cross_sell_product_affinity_pairs.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Gần một nửa giỏ có mì khô cũng mua sốt mì (45,8\%, gấp 10,8 lần bình thường); giấy vệ sinh kéo theo khăn giấy gấp 7,4 lần. Nên làm combo và xếp các cặp này cạnh nhau.

**Lời thoại trình bày:**
> *"Tại Mục 16, nhóm đào sâu vào cấp độ vi mô để tìm ra chính xác những cặp mặt hàng thường xuyên được mua cùng nhau:
> - **Mì khô/Pasta $\to$ Sốt mì:** Bình thường sốt mì chỉ có mặt trong 4,3% tổng số giỏ hàng. Nhưng trong những giỏ đã có mì khô, tỷ lệ có thêm sốt mì tăng vọt lên **45,8% (6.423 giỏ)** — tức hệ số gắn kết tự nhiên (Lift) tăng gấp **10,8 lần**.
> - **Giấy vệ sinh $\to$ Khăn giấy cuộn:** Tỷ lệ mua kèm **27,5% (3.743 giỏ)** so với tỷ lệ nền 3,7%, tức gấp **7,4 lần**.
> - **Phô mai $\to$ Thịt nguội:** Tỷ lệ mua kèm **24,4% (11.420 giỏ)** so với tỷ lệ nền 8,6%, gấp 2,8 lần.
> - Đây là bằng chứng thực nghiệm rõ ràng nhất để đội ngũ bán lẻ trưng bày sản phẩm cạnh nhau hoặc tạo các combo giảm giá mua kèm có căn cứ khoa học."*

---

### Slide 18: 17. Tỷ trọng thâm nhập của nhãn hàng riêng theo từng ngành hàng chủ lực
* **Thời lượng:** 45 giây
* **Trực quan:** Biểu đồ tỷ trọng Doanh thu và Sản lượng tiêu thụ của Nhãn hàng riêng (Private Label) trên 7 ngành hàng (`25_private_label_by_department.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Hàng nhãn riêng chiếm 51,6\% doanh số bánh nhưng quầy thịt mới đạt 5,0\% và mỹ phẩm 9,5\%. Đây là dư địa để thử mở rộng nhãn riêng sang hai ngành này.

**Lời thoại trình bày:**
> *"Tại Mục 17, phân tích sản phẩm nhãn hàng riêng (Private Label) mở ra cơ hội tối ưu hóa biên lợi nhuận ròng:
> - Hàng nhãn riêng do chuỗi siêu thị tự đặt hàng sản xuất thường có biên lợi nhuận cao hơn hàng thương hiệu (bộ dữ liệu không có thông tin giá vốn nên không định lượng được mức chênh).
> - Siêu thị đang làm rất tốt ở quầy bánh mì nướng (chiếm 51,6% doanh thu) và quầy tạp hóa khô (chiếm 27,0% doanh thu và 36,1% sản lượng).
> - Tuy nhiên, tỷ trọng nhãn riêng tại quầy thịt tươi mới chỉ đạt 5,0% và quầy hóa mỹ phẩm chỉ có 9,5%. Đây là dư địa đáng thử nghiệm nếu chuỗi siêu thị muốn mở rộng danh mục nhãn riêng sang các quầy này."*

---

### Slide 19: 18. Phân bổ ngân sách chiết khấu: Giảm giá niêm yết tại quầy và phiếu giảm giá gửi riêng
* **Thời lượng:** 40 giây
* **Trực quan:** Biểu đồ so sánh Quy mô dòng tiền chiết khấu và Tỷ lệ giỏ hàng được áp dụng giữa Markdown và Coupon (`20_markdown_vs_coupon_spend.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Giảm giá dán trên kệ tốn 1,4 triệu USD mà ai cũng hưởng; coupon gửi riêng chỉ tốn 43 nghìn USD nhưng trúng đích. Nên chuyển bớt ngân sách sang tặng coupon đích danh.

**Lời thoại trình bày:**
> *"Mục 18 phân tích bài toán phân bổ ngân sách chiết khấu giữa hai hình thức:
> - Giảm giá niêm yết tại quầy (Markdown) ngốn tới **1,40 triệu USD** và xuất hiện ở 83,7% giỏ hàng. Đây là hình thức cào bằng ai mua cũng được giảm, khiến siêu thị thất thoát biên lợi nhuận trên những khách hàng vốn sẵn sàng trả giá gốc.
> - Ngược lại, phiếu giảm giá (Coupon) gửi riêng từng nhà chỉ tốn **42,6 nghìn USD** (chỉ bằng 1/33 chi phí niêm yết) nhưng kích hoạt đúng nhóm khách hàng nhạy cảm về giá.
> - Ban quản lý siêu thị cần tái cấu trúc lại ngân sách, cắt giảm các khoản giảm giá thụ động tại kệ để chuyển sang phiếu giảm giá gửi đích danh theo từng phân khúc."*

---

### Slide 20: 19. Cấu trúc chiết khấu niêm yết: Tỷ lệ giảm giá tập trung sâu ở các ngành thịt và thủy sản
* **Thời lượng:** 45 giây
* **Trực quan:** Biểu đồ quy mô tiền giảm giá và mức giảm sâu (%) theo từng ngành hàng (`31_markdown_depth_by_department.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Dù tạp hóa tốn nhiều tiền nhất (817K USD), thịt và hải sản đóng gói bị giảm sâu nhất (22--25\%); riêng hai ngành thịt đã tốn 296K USD. Cần rà soát lại định giá và bảo quản thịt cá.

**Lời thoại trình bày:**
> *"Tại Mục 19, khi mổ xẻ chi tiết khoản ngân sách 1,40 triệu USD giảm giá tại quầy:
> - Quầy Tạp hóa khô chiếm khoản tiền giảm giá lớn nhất với **817 nghìn USD** (58,5%), nhưng tỷ lệ giảm giá trên doanh thu chỉ ở mức 16,6%.
> - Đáng chú ý, điểm nóng về mức giảm giá sâu lại tập trung ở các ngành hàng thịt và thủy sản: Thịt tươi giảm trung bình **24,4%** (177 nghìn USD), Thịt đóng gói giảm **22,5%** (119 nghìn USD), và Hải sản đóng gói giảm sâu nhất tới **25,3%** (21 nghìn USD).
> - Riêng hai ngành thịt đã chiếm tới **21,2% toàn bộ ngân sách giảm giá**. Điều này cảnh báo ban quản lý cần rà soát lại quy trình quản lý hạn sử dụng và chiến lược định giá để tránh phải giảm giá thanh lý quá sâu gây tổn thất biên lợi nhuận."*

---

### Slide 21: 20. Tác động của phiếu giảm giá trong cùng hộ gia đình: Xu hướng kích thích giỏ hàng lớn
* **Thời lượng:** 45 giây
* **Trực quan:** Biểu đồ so sánh giá trị giỏ hàng ghép cặp trong cùng hộ gia đình và tỷ lệ hộ có giỏ coupon lớn hơn (`32_within_household_coupon_basket_lift.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Cùng một hộ, chuyến có coupon đạt 63 USD, gấp đôi chuyến không dùng (31 USD) ở 87,2\% số hộ. Nên đặt điều kiện đơn tối thiểu 50 USD để kích thích mua nhiều.

**Lời thoại trình bày:**
> *"Tại Mục 20, để kiểm chứng tác động thực chất của phiếu giảm giá, nhóm thực hiện phân tích ghép cặp nội bộ trên **1.856 hộ gia đình có cả hai loại chuyến đi**:
> - Kết quả cho thấy: Khi sử dụng coupon, giá trị giỏ hàng trung bình đạt **63,43 USD**, cao hơn gấp đôi so với khi không dùng coupon (**31,09 USD**) — chênh lệch tới +32,34 USD mỗi giỏ.
> - Có tới **87,2% số hộ gia đình (1.618 hộ)** có mức chi tiêu giỏ coupon lớn hơn giỏ thông thường.
> - Điều này phản ánh tâm lý người tiêu dùng: họ chủ động gom hàng và để dành phiếu giảm giá cho các chuyến mua sắm tích trữ lớn. Siêu thị nên tận dụng đặc tính này để thiết kế điều kiện coupon kèm ngưỡng hóa đơn tối thiểu nhằm tối đa hóa quy mô giỏ hàng."*

---

### Slide 22: 21. Nhịp điệu mua sắm theo thời gian và giải pháp tối ưu hóa vận hành thu ngân
* **Thời lượng:** 40 giây
* **Trực quan:** Biểu đồ phân phối ngày trong tuần và biểu đồ phân bổ khung giờ mua sắm trong ngày (`03_temporal_combined_rhythm.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** 63\% giỏ hàng dồn vào 11h--18h và gần một phần ba rơi vào 2 ngày cao điểm trong tuần (dữ liệu không cho biết là thứ mấy). Cần tăng nhân viên thu ngân vào các khung cao điểm này.

**Lời thoại trình bày:**
> *"Khép lại 21 nội dung ở Mục 21 với phân tích nhịp điệu vận hành theo thời gian:
> - Hai ngày liên tiếp trong chu kỳ tuần có lượng mua sắm tăng vọt, chiếm tới **31,9% tổng lượt mua** (bộ dữ liệu không công bố ngày đầu tiên là thứ mấy, nên không khẳng định được đó là cuối tuần).
> - Trong ngày, khung giờ từ **11h trưa đến 18h59 chiếm 62,7% tổng số giỏ hàng**, với đỉnh điểm rơi vào 17h–18h chiều.
> - Hai đề xuất vận hành cụ thể cho ban quản lý:
>   1. Tối ưu hóa nhân sự thu ngân và mở tối đa các quầy thanh toán trong khung giờ 11h–18h và hai ngày cao điểm để giải tỏa ùn tắc.
>   2. Thử nghiệm (A/B) giờ gửi tin nhắn ưu đãi trước khung cao điểm, vì dữ liệu không có thông tin về tỷ lệ phản hồi tin nhắn."*

---

### Slide 23: Phụ lục: Phân phối giá trị giỏ hàng thực tế và kỹ thuật biến đổi dữ liệu
* **Thời lượng:** 30 giây (Dành cho phần thảo luận kỹ thuật hoặc phản biện)
* **Trực quan:** Biểu đồ phân phối chi tiêu giỏ hàng với đường Median, Mean và phân tích độ lệch (`02_basket_spend_distribution.png`).
* **Câu kết luận chốt trên slide:** $\to$ **Kết luận:** Đa số đi chợ hết 17 USD, nhưng vài giỏ khủng kéo trung bình lên 29 USD. Mô hình cây không bị ảnh hưởng; với mô hình tuyến tính nên cân nhắc lấy logarit các biến chi tiêu.

**Lời thoại trình bày:**
> *"Tại trang phụ lục kỹ thuật:
> - Giá trị giỏ hàng thực tế có phân phối lệch phải điển hình: giá trị trung vị là 17,18 USD, nhưng giá trị trung bình bị kéo lên tới 29,24 USD bởi các chuyến mua sắm lớn trên 100 USD.
> - Mô hình chính (LightGBM, dạng cây quyết định) không bị ảnh hưởng bởi độ lệch này. Với mô hình tuyến tính, nên cân nhắc chuyển các biến chi tiêu qua hàm logarit để kiểm soát giá trị ngoại lai."*

---

## Bộ câu hỏi & trả lời dự phòng cho phần Q&A (Defense Strategy)

### Câu hỏi 1: Tại sao nhóm không loại bỏ 68% số hộ gia đình bị khuyết thông tin nhân khẩu học trong bảng `hh_demographic` để dữ liệu được sạch hoàn toàn?
**Câu trả lời:**
> *"Dạ thưa quý thầy cô, trong khai phá dữ liệu bán lẻ, việc loại bỏ các mẫu khuyết chỉ phù hợp khi dữ liệu khuyết ngẫu nhiên hoàn toàn (MCAR) và tỷ lệ khuyết nhỏ. Ở đây, có tới 1.699 trên 2.500 hộ (68%) không có thông tin nhân khẩu học.
> Nếu loại bỏ 68% số hộ này, chúng ta sẽ phạm phải sai lầm nghiêm trọng về **sai lệch chọn mẫu (Selection Bias)**: mô hình sẽ chỉ học được hành vi của nhóm khách hàng chịu cung cấp thông tin cá nhân.
> Kiểm tra nhãn cho thấy dữ liệu khuyết **không** ngẫu nhiên: nhóm không khai báo (`UNKNOWN`) có tỷ lệ mua hàng trong 7 ngày chỉ **41,9%**, so với **77,7%** ở nhóm có khai báo, và đi chợ ít hơn hẳn (80 so với 175 chuyến). Chính vì vậy càng không thể loại bỏ họ: mô hình sẽ chỉ học được hành vi của khách trung thành. Giải pháp là giữ nguyên toàn bộ 2.500 hộ và mã hóa nhóm khuyết thành một danh mục riêng mang tên `UNKNOWN`. Cách làm này vừa bảo toàn 100% dung lượng mẫu nghiên cứu, vừa cho phép mô hình khai thác giá trị từ chính hành vi không khai báo thông tin."*

### Câu hỏi 2: Có hiện tượng rò rỉ dữ liệu (Data Leakage) khi tính toán các đặc trưng Recency, Frequency và Campaign tại mốc chốt sổ $t_0$ hay không?
**Câu trả lời:**
> *"Dạ hoàn toàn không có rò rỉ dữ liệu. Nhóm chúng em tuân thủ nghiêm ngặt nguyên lý **Point-in-Time Discipline**:
> - Toàn bộ các đặc trưng đầu vào chỉ được phép truy vấn dữ liệu giao dịch và chiến dịch thỏa mãn điều kiện $DAY \le t_0$.
> - Cụ thể: Với đặc trưng chiến dịch tiếp thị, nhóm kiểm tra điều kiện $START\_DAY \le t_0 \le END\_DAY$, nghĩa là tại đúng ngày $t_0$, siêu thị đã biết rõ hộ đó đang có chiến dịch gửi đến nhà hay chưa.
> - Cửa sổ tính toán nhãn mục tiêu là khoảng thời gian tương lai độc lập hoàn toàn: $DAY \in (t_0, t_0 + 7]$.
> - Nhóm đã xây dựng bộ kiểm thử tự động (`test_data_quality.py`) để khẳng định không có bất kỳ bản ghi nào sau $t_0$ bị rò rỉ vào ma trận đặc trưng."*

### Câu hỏi 3: Tại sao nhóm lại khẳng định Spend và Breadth cung cấp tín hiệu bổ trợ độc lập cho Frequency? Nhóm đã chứng minh như thế nào?
**Câu trả lời:**
> *"Dạ thưa quý thầy cô, trong toàn bộ tập dữ liệu, Frequency, Spend và Breadth đều có tương quan dương với nhau. Tuy nhiên, nếu chỉ nhìn tương quan đơn biến thì không thể biết liệu Spend và Breadth có giá trị gia tăng (incremental value) hay chỉ là bản sao của Frequency.
> Để bóc tách, nhóm đã sử dụng phương pháp **phân tầng kiểm soát (Stratified Control)**:
> Cố định nhóm hộ gia đình có cùng mức tần suất đi chợ trung bình (6–15 giỏ trong 90 ngày). Khi số chuyến đi đã được cố định, những hộ mua $\ge 11$ ngành hàng đạt xác suất mua **60,2%**, so với **41,5%** ở hộ chỉ mua 1–4 ngành ($\Delta = +18,7$ điểm %). Tương tự, tầng chi tiêu từ 700 USD đạt **63,2%** so với **41,4%** ở tầng dưới 100 USD.
> Tuy nhiên, phân tầng theo một biến tần suất chưa loại hết sự trùng lặp thông tin. Khi kiểm tra bằng thí nghiệm ablation trên mô hình đầy đủ (đã có các biến tần suất ở nhiều cửa sổ và độ trễ), thêm độ rộng ngành hàng không cải thiện độ chính xác. Vì vậy nhóm kết luận Spend và Breadth có giá trị mô tả và kinh doanh, nhưng không mang thêm tín hiệu dự báo độc lập."*

### Câu hỏi 4: Nhóm At-Risk trong ma trận RFM chỉ có 52 hộ (2.1%), tại sao lại xem đây là trọng tâm cứu vãn kinh doanh khẩn cấp?
**Câu trả lời:**
> *"Dạ thưa thầy cô, tuy về số lượng chỉ có 52 hộ (chiếm 2,1% panel), nhưng về mặt tài chính, nhóm này đã chi **244.000 USD** trong 2 năm — chiếm **3,0% tổng doanh thu** của chuỗi siêu thị, tức khoảng 120 nghìn USD mỗi năm.
> Đặc điểm của 52 hộ này là: Giá trị giỏ hàng trung bình AOV của họ rất cao (**43,8 USD** — cao hơn cả nhóm VIP thông thường), chứng tỏ đây là những khách hàng gia đình lớn từng chi tiêu rất đậm tại siêu thị. Tuy nhiên, họ đã vắng trung vị **60 ngày** (trung bình **83,2 ngày**).
> Tìm được khách mới chi tiêu ở mức này thường tốn kém hơn nhiều so với gửi ưu đãi kéo khách cũ quay lại (win-back). Do quy mô chỉ 52 hộ, chi phí gửi thư hay gọi điện trực tiếp là rất nhỏ, trong khi doanh thu có thể giữ lại khoảng 120 nghìn USD mỗi năm nếu họ quay lại mức mua cũ. Hiệu quả thật cần được đo bằng thử nghiệm A/B."*

### Câu hỏi 5: Tại sao đường cong Lorenz của siêu thị lại cho thấy Top 20% hộ chỉ đóng góp 53.0% doanh thu, trong khi quy luật Pareto kinh điển thường là 80/20?
**Câu trả lời:**
> *"Dạ thưa hội đồng, đây là một phát hiện thực nghiệm rất đặc trưng của ngành bán lẻ hàng tiêu dùng nhanh (FMCG) và siêu thị thực phẩm:
> - Quy luật Pareto kinh điển 80/20 (20% khách tạo 80% doanh thu) thường xuất hiện phổ biến trong ngành thời trang xa xỉ, thương mại điện tử, hoặc dịch vụ B2B, nơi có những khách hàng cá biệt chi tiêu gấp hàng trăm lần người bình thường.
> - Ngược lại, trong siêu thị bán lẻ thực phẩm, hàng hóa chủ yếu là nhu yếu phẩm thiết yếu (gạo, sữa, thịt, rau củ). Một gia đình dù giàu có đến đâu thì nhu cầu ăn uống hàng ngày cũng có giới hạn sinh học tự nhiên, không thể ăn gấp 100 lần hộ khác được.
> - Do đó, mức phân hóa doanh thu trong bán lẻ thực phẩm có xu hướng thoái triển về mức trung bình cao: Top 20% hộ đóng góp **53,0% doanh thu**, và cần **44,0% số hộ** để tích lũy 80% doanh thu. Hệ số Gini đạt **0,5028** phản ánh chính xác cấu trúc kinh tế phân hóa tự nhiên của ngành FMCG."*
