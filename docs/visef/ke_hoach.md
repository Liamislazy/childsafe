# ChildSafe: kế hoạch cải thiện dự án (ViSEF 2026–2027)

Bản làm việc đồng bộ ngày 23/12/2026 theo Google Doc [ChildSafe: kế hoạch cải thiện dự án (ViSEF)](https://docs.google.com/document/d/1KBe2hJ4o4_eLKEp-fOihZ06cSh7WDvQlcPvhiVgkr2E/edit) (cập nhật 21–22/12/2026). Nhóm quyết định phương pháp, trực tiếp thực hiện nghiên cứu và ghi phạm vi hỗ trợ AI vào nhật ký.

**Kết thúc nghiên cứu chậm nhất 09/01/2027.** Công văn 7292/BGDĐT-GDPT quy định đơn vị dự thi gửi hồ sơ về Bộ muộn nhất **15/01/2027.** Nhóm dự kiến chốt kết quả **08/01** và bàn giao trường **12/01**, hoặc sớm hơn nếu trường có hạn nội bộ.

**Ngày 27/12**, Khoa và Lâm chọn phương án dựa trên số đo. Trước đó chỉ làm bản thử tối thiểu để kiểm tra tải, đồng bộ và khả năng phân biệt vật gần thật với vật chồng lên miệng trên ảnh.

## 1. Nguyên tắc

- Đo hệ thống gốc trước khi thay đổi. Đối chiếu tỉ lệ phát hiện sự kiện, báo nhầm trên giờ âm tính có nhãn, độ trễ và thời gian quan sát được. Ghi số đếm, thời lượng và độ bất định.
- Chỉ dùng tập phát triển (dev) để chọn bố trí và chỉnh ngưỡng. Tập kiểm thử dùng người lớn khác và phiên riêng. Chấm một lần sau khi khóa cấu hình.
- Kết quả xấu vẫn ghi lại. Một thay đổi không giúp gì cũng là một phát hiện.
- Chỉ thử với mô hình hoặc người lớn đã đủ thủ tục và đồng ý bằng văn bản. Dùng đạo cụ mềm, đầu tù, không nuốt được, dừng trước miệng. Chỉ lưu số liệu và nhãn, không lưu ảnh hay video người.

## 2. Hiện trạng (đo ngày 21/12)

Phép thử thăm dò dùng một video 24 giây chưa gán nhãn, lấy mẫu 4,5 khung/giây.

| Cấu hình detector | Dòng có vật (trên khoảng 330) | Vật gần miệng | Tên vật nhận ra |
| --- | --- | --- | --- |
| YOLO11s, ảnh 640 (hiện tại) | 11 | 0 | kéo 5, bút 3, điện thoại 3 |
| YOLO11m, ảnh 640 | 15 | 1 | kéo 6, điện thoại 4, thìa 2, bút 2, cà vạt 1 |
| YOLO11s, ảnh 960 | 12 | 1 | bút 5, điện thoại 3, cà vạt 3, kéo 1 |
| YOLO11s, ngưỡng 0,25 | 17 | 0 | kéo 7, bút 5, điện thoại 3, xúc xích 1, cà vạt 1 |

Số dòng có vật thay đổi từ 11 đến 17 theo cấu hình. Tên vật thay đổi trong cùng video. Bảng chưa cho biết lần nào đúng hoặc liệu có cải thiện phát hiện sự kiện. Kết quả kiểm 21/12: mỗi dòng là một người trong một khung hình. Video có 109 khung, trung bình khoảng 3 dòng mỗi khung, vì bộ theo dõi tạo 7 mã người (YOLO11m: 10) và vẫn giữ mã khi tạm không thấy người (98 dòng ở YOLO11s). Ở YOLO11m có 1 dòng còn tên kéo dù khung đó không có vật, nên đúng là kéo 6, tổng 15.

Trong phiên kế tiếp, ghi riêng ba bước trên mỗi góc nhìn gồm thấy vật, gán đúng vật cho tay và đủ bằng chứng vật ở gần miệng. Dùng kết quả này để xác định lỗi nào camera thứ hai có thể giúp sửa.

### Đã làm được (cập nhật 22/12)

- Mã đo khoảng cách miệng–vật theo mm từ hai camera và công cụ hiệu chuẩn bằng bàn cờ (`scripts/calibrate_stereo.py`).
- Tìm ra lỗi của cách đo đầu tiên: mỗi camera có thể chọn một đầu khác nhau của cùng một vật. Trong mô phỏng, có lượt lệch tới 96 mm.
- Thay bằng cách tính khoảng cách nhỏ nhất mà đường viền vật ở cả hai ảnh cho phép. Trong 300 lượt mô phỏng lý tưởng, cách này không lần nào báo xa hơn thực tế.
- Phép kiểm ba kết quả: xa, có thể gần, chưa kết luận. Khi ghép lệch giờ quá mức, thiếu vật hoặc hai góc thấy hai vật khác nhau, phép kiểm trả về chưa kết luận và giữ quyết định gốc.
- Ghép khung một-một giữa hai camera và ước lượng độ lệch giờ từ một nguồn sáng nhấp nháy không đều.
- Công cụ đo hai camera (`scripts/measure_two_cameras.py`), ghi ra `tai.csv` và `dong_bo.csv`. Đã chạy hết một lượt bằng ảnh giả.
- Thử độ bền trong mô phỏng: hai camera lệch góc 15–60°, B bị xê dịch 0–2°, khung lệch 30 ms. Trong 800 lượt vật ở gần miệng, không lượt nào bị bác nhầm. Khi B xê dịch 2°, khoảng nửa số lượt gần thành chưa kết luận, nên phải hiệu chuẩn lại.
- Mã phép kiểm khi B mất miệng (mục 24/12), chạy song song với bản chỉ kiểm khi cả hai thấy miệng. Trong mô phỏng, 0/720 ca gần bị bác nhầm. Đổi lại, vật cách 150 mm chỉ được nhận là xa ở 16/120 lượt với cài đặt an toàn mặc định.
- Công cụ kiểm hiệu chuẩn bằng thước cho ngày 23/12 (`scripts/check_stereo.py`) và bàn cờ A4 để in (`docs/visef/ban_co_a4.pdf`).
- Công cụ cho ngày 25–27/12 (`scripts/score_two_cameras.py`): xáo 24 lượt gần–xa, chấm cặp, chấm 4 lỗi, so sự kiện và lập phiếu đạt hoặc không đạt. Mức đạt để trống, nhóm điền trước khi đo.
- Hướng dẫn chạy từng ngày (`docs/visef/huong_dan_22_27_12.md`), trang đèn đồng bộ (`docs/visef/den_dong_bo.html`) và bản nháp nhật ký hỗ trợ AI (`docs/visef/nhat_ky_ai.md`).
- Toàn bộ kiểm thử tự động chạy lại ngày 22/12: 404 đạt, 3 bỏ qua, không có lỗi.
- **Bản vá hai lỗi hợp nhất camera (22/12, xem [ban_nhap_sua_loi_stereo.md](ban_nhap_sua_loi_stereo.md)):** kiểm tra duy nhất một vật rõ ràng ở mỗi góc trước khi cho phép `far`, đưa hộp mặt vào vùng che khả dĩ cùng bàn tay, và trả `unknown` khi mask chạm mép ảnh.

Chưa kiểm chứng: mọi con số trên là mô phỏng, chưa chạy với hai camera thật. Ở bản trước khi vá, khi hai góc chọn hai vật khác nhau, mô phỏng bác nhầm 3/120 ca gần; khi 40% đầu vật bị che ở B, bác nhầm 1/120. Các ngưỡng đang là giá trị tạm. AI viết phần mã này, nhóm cần đọc hiểu và ghi vào nhật ký hỗ trợ AI.

### Cải thiện kỹ thuật: chạy nhanh trên máy yếu

Máy yếu được giả lập bằng cách tắt GPU và chỉ dùng 4 nhân tiết kiệm điện của laptop. Trên đó mỗi khung mất khoảng 530–590 ms.

- Khởi động nạp sẵn model khuôn mặt và bàn tay. Khung đầu tiên có người giảm từ 5.812 xuống 377 ms.
- Chạy song song model mặt và tay, tính độ sáng và độ nét bằng OpenCV. Hai phần này giảm từ khoảng 263 xuống 190 ms mỗi khung. Trên 22 khung thử, số đo và cảnh báo giống hệt bản cũ.
- Chạy bộ dò trên GPU tích hợp của Intel bằng OpenVINO. Cả hệ thống giảm từ khoảng 400 xuống 220 ms mỗi khung. Trên 240 ảnh có nhãn, số vật tìm được không đổi: 175/388. Máy không có GPU này thì chạy như cũ.
- Thử ảnh nhỏ hơn: cỡ 320 tìm được ít vật nhỏ hơn (6 so với 11 trên 28), nên giữ cỡ 640.
- Đo lại trên một máy yếu thật. Mục tiêu dưới 250 ms mỗi khung. Từ 23/12 hệ thống chỉ bỏ khung cũ hơn 0,5 giây, nhưng khung càng chậm thì báo càng muộn (`docs/toc_do_phan_ung.md`).

### Cải thiện kỹ thuật: kiến trúc nhận dạng vật

Đo trên cách chia không rò rỉ, chọn tổ hợp chỉ bằng tập val. Chi tiết và cách đọc số nằm ở [kien_truc.md](kien_truc.md).

- Hợp nhất 3 mạng khác kiến trúc: test tăng từ 92,0% lên 93,5%. Thêm nhiều góc nhìn mỗi vật: 193/201 vật (96,0%). Tập val khó hơn, chỉ 91,7%; gộp hai tập là 93,9%.
- Viết phép giới hạn bỏ sót tính theo vật thay vì theo ảnh. Mục tiêu bỏ sót tối đa 5%: cách đếm theo ảnh vượt mức (5,3–5,7%), cách đếm theo vật giữ được (3,0–4,4%).
- Huấn luyện thêm mạng nền DINOv2 và học tương phản, đánh giá chéo 5 phần (mốc phấn đấu 94%, đạt bao nhiêu báo bấy nhiêu) — để sau đợt nộp nếu không kịp trước 09/01.
- Chưng cất các mạng thành một mạng nhỏ rồi mới nối vào app. Bản hiện tại mất khoảng 164 ms mỗi ảnh nên chưa chạy trực tiếp được.
- So với bài Ramadan và cộng sự (2025): bài đó báo đúng 92% khi không có vật, 74% khi có vật. Nhóm đọc toàn văn rồi thử cùng kiểu tình huống.
- Viết bộ dự đoán vật sắp tới miệng, tinh chỉnh bằng thuật toán bầy sói xám. Trên mô phỏng, báo trước trung bình 0,099 giây so với 0,011 giây của quy tắc cũ, báo nhầm 5,4% so với 3,6%.
- Quay video người lớn thấy rõ cả mặt lẫn tay, đứng cách camera 1–1,5 m, rồi đo bộ dự đoán trên người thật. Video hiện có chỉ dùng được 17 trong 394 dòng nên chưa nối vào app.

## 3. Phân công và các phép thử

### Chuẩn bị thiết bị, nhãn và hệ thống đối chứng

- **Khoa** phụ trách liên hệ thầy, xác nhận hạn nội bộ và thủ tục, mời bác sĩ nhi, chuẩn bị nhãn và nhật ký. Khoa vận hành hai luồng, ghi dấu thời gian, lý do báo và lý do từ chối phép kiểm.
- **Lâm** phụ trách thiết bị, bố trí và hiệu chuẩn camera, đo sai số bằng thước, lập bảng đối chứng và phân tích số liệu. Khi thử với người lớn, một bạn vận hành, bạn kia gán nhãn độc lập và đổi vai giữa các phiên.
- Cả hai chốt bản mã, cấu hình, model, một người và một vật đủ lớn mà bộ dò đã nhận được. Chạy thử trọn quy trình lấy số gốc trước khi thu. Dùng `evaluate_alerts.py` trên bản mã đã xác nhận và kiểm tra riêng cách so sánh hai luồng và lý do báo. Chọn camera đơn tốt hơn trên dev, giữ luật chỉ đo khoảng cách tay–miệng làm đối chứng phụ.

### 22/12 chuẩn bị phần mềm, 23/12 xác nhận nguồn và đo hai camera

- Ngày 23/12 Lâm đo A riêng, B riêng và A+B trên cùng laptop, cảnh và cấu hình. Ghi FPS theo luồng, p90 khoảng hở giữa khung, khung quá hạn và độ phân giải thực. Ghi rõ lượt mà bộ dò chưa chạy đủ các bước.
- Ngày 23/12 Khoa xác nhận mã nguồn A/B bằng cách che từng ống kính và ghi mã ứng với camera vật lý. Sau đó dùng tín hiệu chung để đo lệch khi đủ tải. Ghi p90 lệch cặp và tỉ lệ ghép một-một hợp lệ.
- Hai bạn ghi trước mức chấp nhận về tải, đồng bộ và độ trễ. Nếu hai luồng quá tải, thử một thay đổi rồi đo lại. Nếu vẫn quá tải, giữ camera đơn. Nếu chạy được nhưng chưa ghép đúng thời điểm, chỉ so hai góc độc lập.

### 23–25/12 · Kiểm tra gần–xa trên giá

- Lâm hiệu chuẩn hai bố trí và kiểm bằng các vị trí ngoài bộ hiệu chuẩn. Đo sai số chiếu theo pixel và sai số khoảng cách bằng thước. Khoa tạo các cặp gần–xa nhìn gần như giống nhau ở A và giữ nhãn chuẩn đến khi có kết quả.
- Thử phép kiểm khi B mất dấu miệng. Dùng hướng nhìn A và mốc 3D gần nhất để ước lượng vùng gần miệng, cộng sai số rồi chiếu sang B. Chỉ phản biện khi vùng bao đủ cùng vật nằm ngoài vùng chiếu. Thiếu đầu vật, lệch thời điểm, mốc cũ quá lâu hoặc chưa chắc cùng vật thì quay về quyết định gốc.
- Dùng ca 24/12 để chỉnh và cặp mới 25/12 để kiểm. Ghi số cặp phân biệt được, số ca gần bị bác nhầm và ca thiếu dữ liệu. Tách che mốc bằng phần mềm khỏi mất dấu tự nhiên.

### 26–27/12 · Chọn phương án sẽ triển khai

- Khoa chạy bản thử song song với hệ thống gốc, chỉ ghi quyết định giả định. Nếu chưa đủ thủ tục với người lớn, làm trên mô hình và ghi phạm vi đã thử.
- Lâm đếm số đợt A nghi gần mà B mất miệng nhưng còn thấy đủ cùng vật, ghép đúng giờ và còn mốc dùng được trước lúc báo. Trên cùng sự kiện, ghi báo nhầm sửa được, cảnh báo đúng bị mất, báo nhầm mới và độ trễ tăng.
- Ngày 27/12, chỉ giữ phép kiểm khi B mất miệng nếu hai luồng đạt, phép thử trên giá đạt và có đủ cơ hội sửa báo nhầm trong giới hạn bỏ sót, độ trễ đã ghi trước. Nếu chưa đạt, chọn hình học khi cả hai thấy miệng, chọn góc rõ hơn hoặc quay về camera đơn tùy số liệu. Hai bạn ghi phương án, tệp minh chứng và phần chưa đo vào nhật ký.

### 28/12–03/01 · Hoàn thiện trên dev và khóa cấu hình

- Khoa tích hợp đúng phương án đã chọn, chuẩn bị xuất số liệu và kiểm thử khi mất cặp. Chấm riêng cảnh báo cầm dao/kéo đã bật từ trước và cảnh báo mới do vật tới gần miệng.
- Lâm chốt bố trí, model, ngưỡng và cách ghép theo dev. Ghi riêng độ phủ tay–miệng, recall toàn phiên kể cả lúc mất dấu, FA/giờ trên đoạn âm tính rõ nhãn, trễ trung vị và p90. So một camera với hai camera. Nếu giữ phép kiểm khi B mất miệng, so thêm với cùng hệ thống chỉ dùng hình học khi cả hai thấy miệng.
- Ngày 03/01, hai bạn khóa bản mã, mô hình, cấu hình, bố trí, quy tắc gán nhãn và cách tính. Ghi mã băm và giữ bộ test riêng.

### Chuẩn bị demo và hồ sơ song song

- Khoa xác nhận giấy tờ, lịch ký và lịch bàn giao với trường. Chuẩn bị nhật ký và khai báo phạm vi hỗ trợ AI. Lâm rà bảng số liệu, nguồn hình và đối chiếu báo cáo với tệp gốc.
- Giữ demo ngắn gồm một ca đáng chú ý, một hành động bình thường và một ca mất dấu. Dùng cấu hình đã kiểm chứng, xác nhận lệnh chạy khớp bản mã thực tế. Có thể dùng đầu mô hình khi diễn tập. Chuẩn bị poster theo hướng dẫn nộp riêng.

### 04–09/01 · Kiểm thử độc lập và chốt kết quả

- Từ 04 đến 06/01, Khoa điều phối thu phiên test. Một người vận hành và một người gán nhãn không thấy cảnh báo. Lâm kiểm tra tách người, mã phiên và thời lượng âm tính. Mục tiêu là ít nhất 5 người lớn khác dev và 60 phút âm tính rõ nhãn. Ghi số thực đạt và giới hạn nếu thiếu.
- Ngày 07–08/01, Lâm chấm một lần và xuất bảng đối chứng. Khoa kiểm tra ca lỗi và cách quy sự kiện cho từng cảnh báo. Cả hai chốt kết quả ngày 08/01, rà nhật ký và kết thúc nghiên cứu chậm nhất 09/01.

## 4. Lịch đến ngày nộp

| Thời gian | Việc và bàn giao |
| --- | --- |
| 21–22/12 | Khoa xác nhận thủ tục và chuẩn bị thử phần mềm. Lâm chuẩn bị thiết bị và rà cách đo. Xác nhận mã A/B vào 23/12. |
| 23–25/12 | 23/12 xác nhận A/B rồi đo tải, đồng bộ và hiệu chuẩn. Đến 25/12, Lâm kiểm sai số và Khoa ghi nhãn gần–xa để quyết định có thử tiếp hình học. |
| 26–27/12 | Thử nhỏ, đếm cơ hội và ca lỗi. Khoa và Lâm cùng chốt một phương án ngày 27/12. |
| 28/12–03/01 | Khoa tích hợp, Lâm so đối chứng trên dev. Hai bạn khóa cấu hình ngày 03/01. |
| 04–09/01 | Thu test 04–06/01, chấm và chốt kết quả 08/01. Kết thúc nghiên cứu chậm nhất 09/01. |
| 10–15/01 | Bàn giao trường mục tiêu 12/01 hoặc theo hạn nội bộ sớm hơn. Đơn vị gửi hồ sơ về Bộ muộn nhất 15/01. |

### Lịch thử hai camera từng ngày, 21–27/12/2026

A và B là hai camera cố định. Giữ A làm góc chính trong đợt thử. So camera đơn với cách chọn góc rõ hơn. Nếu dùng hình học, so thêm hai phiên bản trên cùng sự kiện. Một phiên bản chỉ kiểm tra khi cả hai thấy miệng. Phiên bản kia kiểm tra thêm khi B mất miệng nhưng vẫn thấy đủ cùng vật. Phiên bản mới chỉ ghi quyết định giả định.

Mỗi lượt dùng một đầu mô hình hoặc một người lớn đủ thủ tục và một đạo cụ mềm, đầu tù, không nuốt được. Dừng trước miệng. Chỉ lưu số liệu và nhãn. Các lượt tuần này dùng để chọn phương án, tách khỏi tập kiểm thử tháng 1.

#### Thứ Hai 21/12 · Chuẩn bị thiết bị và chốt cách đo

- **Khoa:** Xác nhận hạn nội bộ, phạm vi được duyệt và thủ tục với thầy. Chọn thư mục, bản mã, môi trường Python và model trên máy thi. Kiểm kê tệp và kiểm tra nạp model.
- **Lâm:** Chuẩn bị hai camera, giá, bàn cờ, thước, đầu mô hình và đạo cụ bộ dò nhận được. Đo kích thước ô bàn cờ. Xác nhận mã A/B và cổng thực vào 23/12.
- **Bàn giao:** Sơ đồ bố trí chuẩn bị, phiên bản chạy và phiếu ngưỡng dự kiến.

#### Thứ Ba 22/12 · Rà phần mềm bằng dữ liệu giả

- **Lâm:** Rà cách tính FPS, khoảng hở giữa khung, khung quá hạn và tỉ lệ ghép. Kiểm tra báo cáo có ghi nguồn, phiên, cấu hình và thư mục xuất của từng lượt.
- **Khoa:** Tái hiện hai ca mô phỏng còn bác nhầm, gồm A/B chọn hai vật khác nhau và đầu vật bị che ở B. Lưu đầu vào và kết quả hiện tại. Kiểm tra nhánh trả về chưa kết luận và giữ quyết định gốc khi thiếu căn cứ ghép cùng vật hoặc chưa thấy đủ vật.
- **Bàn giao:** Bảng ca tái hiện ([ban_nhap_sua_loi_stereo.md](ban_nhap_sua_loi_stereo.md)), kết quả trước và sau nếu có sửa, cùng cấu hình và lệnh để đo ngày 23/12. Đánh dấu tệp tạo bằng dữ liệu giả.

#### Thứ Tư 23/12 · Xác nhận mã A/B, đo tải và hiệu chuẩn

- **Lâm:** Sau khi xác nhận nguồn, đo A riêng, B riêng và A+B cùng chạy, ghi FPS, khoảng hở p90 và khung quá hạn. Nếu đủ tải, giữ A cố định và hiệu chuẩn hai vị trí B. Lưu tham số và đánh dấu chân máy.
- **Khoa:** Che từng ống kính để xác nhận mã nguồn A/B và ghi cổng, độ phân giải thực. Đo lệch từ tín hiệu thời gian chung và tỉ lệ ghép hợp lệ. Khi hiệu chuẩn, giữ riêng nhãn thước ở các vị trí kiểm tra.
- **Bàn giao:** `23/tai.csv`, `23/dong_bo.csv`, sơ đồ bố trí, tệp hiệu chuẩn và `23/sai_so.csv` nếu đủ điều kiện. Chấm tải và đồng bộ trước, sau đó chọn bố trí theo sai số và khả năng thấy vật ở B.

#### Thứ Năm 24/12 · Dựng cặp gần–xa để chỉnh phép kiểm

- **Khoa:** Đặt mốc môi trên mô hình. Dịch cùng một vật dọc hướng nhìn A để hai vị trí gần và xa có hình chiếu tương tự. Đo khoảng cách ngắn nhất đến vật bằng thước. Giữ nhãn và số đo chuẩn ngoài đầu vào thuật toán.
- **Lâm:** Lấy mốc 3D lúc cả hai thấy môi, rồi thử giấu mốc B. Từ hướng nhìn A và mốc 3D gần nhất, ước lượng vùng gần, cộng sai số rồi chiếu sang B. Chỉ ghi phản biện nếu vùng bao đủ cùng vật nằm ngoài vùng chiếu. Nếu vật giao vùng, bị che đầu, ghép lệch hoặc mốc quá cũ, giữ quyết định gốc và ghi lý do.
- **Bàn giao:** `24/nhan_gia.csv`, `24/du_doan.csv` và danh sách vị trí mới dành cho ngày 25. Ghi rõ nếu phép thử dùng mốc thủ công.

#### Thứ Sáu 25/12 · Kiểm tra trên cặp mới và thử lỗi

- **Khoa:** Xáo thứ tự gần–xa và giữ nhãn đến hết lượt. Gợi ý 12 cặp mới, tức 24 lượt, lấy từ 3 vị trí × 2 hướng vật × 2 lần đặt lại. Giữ cả cặp A chưa nghi gần để tính đủ mẫu số.
- **Lâm:** Ghi quyết định trước khi mở nhãn. Đếm cặp giữ được ca gần và phản biện đúng ca xa, ca gần bị loại nhầm và ca chưa kết luận. Cùng Khoa thử 4 lỗi riêng gồm che đầu vật, mất camera B, ghép trễ và thiếu mốc 3D cũ.
- **Bàn giao:** `25/cap_kiem_tra.csv` và `25/loi.csv`. So tiêu chí 3–5. Nếu sửa sai sót sau khi xem nhãn, dùng cặp mới để kiểm lại.

#### Thứ Bảy 26/12 · Thử trên cùng sự kiện

- **Khoa:** Chạy hai phiên bản cùng lúc trên một luồng dữ liệu thử và giữ nguyên cảnh báo gốc. Người gán nhãn không thấy hoặc nghe cảnh báo. Khóa nhãn trước khi xem kết quả. Ghi riêng cảnh báo đã bật do cầm vật từ trước.
- **Lâm:** Nếu đủ thủ tục, thử 2 phiên sinh hoạt × 15 phút và một nhóm kịch bản gần, quay đầu hoặc mất mốc B. Đổi vai vận hành và gán nhãn với Khoa giữa hai phiên. Tách mất dấu tự nhiên khỏi che giả. Chưa đủ thủ tục thì chỉ thử trên mô hình và ghi rõ phạm vi.
- **Bàn giao:** `26/nhan.csv`, `26/quyet_dinh.csv` và thời lượng âm tính có nhãn. Tính cơ hội theo đợt có đủ bằng chứng trước lúc báo, ghi cả lần phép kiểm từ chối. Giữ riêng kịch bản dựng và sinh hoạt.

#### Chủ nhật 27/12 · Chọn một phương án

- **Lâm:** Ghép theo mã sự kiện. Đếm báo nhầm được sửa, báo nhầm mới, cảnh báo đúng bị mất và độ trễ tăng. Tính riêng mức nguy hiểm và mọi mức cảnh báo. Ghi kết quả toàn phiên và nhóm B mất dấu miệng.
- **Khoa:** Rà đúng người, vật, thời điểm và nguyên nhân ở các ca hai phiên bản bất đồng. Giữ sự kiện mất quan sát trong mẫu số recall. Kiểm tra bảng có tệp minh chứng cho từng kết luận.
- **Bàn giao:** `27/quyet_dinh.md`. Hai bạn ghi phương án, tiêu chí không đạt hoặc chưa đo, tệp minh chứng, lỗi chính và người phụ trách việc ngày 28/12.

#### Phiếu đạt hoặc không đạt ngày 27/12

Điền ngưỡng trước phép đo, kèm ngày và người xác nhận. Mỗi dòng ghi số thực đo, tệp minh chứng và chọn Đạt, Không đạt hoặc Chưa đo.

| Tiêu chí | Mức đạt chốt trước khi đo | Số đo và minh chứng | Kết quả |
| --- | --- | --- | --- |
| 1. Tải hai luồng | Mỗi luồng có p90 khoảng hở ≤ ___ ms và khung quá hạn ≤ ___%. | A: ___  B: ___ `23/tai.csv` | Chưa đo |
| 2. Đồng bộ | p90 lệch tuyệt đối ≤ ___ ms. Cặp hợp lệ / khung A cần kiểm ≥ ___%. | ___ ms / ___% `23/dong_bo.csv` | Chưa đo |
| 3. Hiệu chuẩn | Sai số chiếu ≤ ___ px và sai số khoảng cách ≤ ___ mm trên điểm kiểm tra độc lập. | ___ px / ___ mm `23/sai_so.csv` | Chưa đo |
| 4. Gần–xa trên giá | Phân biệt đúng ≥ ___ / ___ cặp. Ca gần bị bác nhầm ≤ ___. Ghi cả số cặp A nghi gần ở hai lượt. | ___ / ___ cặp, ___ ca gần bị bác nhầm `25/cap_kiem_tra.csv` | Chưa đo |
| 5. Xử lý thiếu bằng chứng | Quay về đối chứng khi gặp ≥ ___ / 4 lỗi. Mức đề xuất là 4/4. | ___ / 4 `25/loi.csv` | Chưa đo |
| 6. Giá trị khi B mất miệng | Có ≥ ___ đợt đủ điều kiện. Số báo nhầm sửa được trừ báo nhầm mới ≥ ___. Báo đúng bị mất ≤ ___. | ___ cơ hội / ___ báo nhầm giảm ròng / ___ ca mất `26/quyet_dinh.csv` | Chưa đo |
| 7. Độ trễ tăng thêm | p90 của hiệu thời điểm báo mới trừ báo gốc ≤ ___ ms trên các sự kiện cả hai cùng bắt được. | ___ ms / ___ ca ghép `26/quyet_dinh.csv` | Chưa đo |

**Chọn phương án:** Nếu tải và đồng bộ đạt, hình học hoạt động trên lượt kiểm tra mới, và nhánh khi B mất miệng đem lại lợi ích trong giới hạn đã chốt, giữ nhánh đó để đánh giá song song. Nếu chưa đủ, dùng hình học khi cả hai thấy miệng hoặc chọn góc quan sát rõ hơn. Nếu hai luồng quá tải, dùng camera đơn.

- Quyết định ngày 27/12: ___
- Tệp minh chứng: ___ · Khoa xác nhận: ___ · Lâm xác nhận: ___

## 5. Hạng mục hoãn sau đợt nộp

- Nhóm có thể tiếp tục cải thiện sản phẩm sau khi nộp. Lưu bản đã nộp và ghi phiên bản, ngày cùng nội dung thay đổi khi tiếp tục phát triển. Khi giới thiệu phiên bản mới, ghi rõ phần cải thiện sau nộp và số liệu thuộc phiên bản nào.
- Huấn luyện lại detector với SAM, bỏ phiếu tên vật và phân tuổi.
- **Học chuyển động bất thường (H7)**, làm sau 15/01 để so sánh, không thay hệ thống. Câu hỏi: mô hình học cử động bình thường có bắt thêm sự kiện mà bộ dò bỏ sót không, và báo nhầm có tăng không?
  - Trước khi làm, hỏi lại thầy: ý thầy là thay phần nhận diện vật hay thêm mô hình cử động? Trẻ nhỏ hay đưa đồ lên miệng, nên cần thống nhất cái gì được tính là bình thường.
  - Đặc trưng lấy từ số liệu đã có: khoảng cách tay–miệng, tốc độ tay, thời gian tay ở gần miệng. Train Isolation Forest chỉ trên đoạn âm tính rõ nhãn của dev.
  - So ba cách trên cùng dev: chỉ luật hiện tại, chỉ bất thường, và kết hợp. Bất thường đứng một mình chỉ báo vàng; đỏ vẫn cần nhận ra vật. **Xong khi** có bảng recall và FA/giờ cho ba cách. Không giúp được thì vẫn ghi lại như một phát hiện.
- Camera IP gắn trần, camera chiều sâu, VLM, SAHI và mở rộng ứng dụng.
- Phạm vi thử nghiệm của ChildSafe giới hạn ở mô hình và người lớn đã đủ thủ tục.
