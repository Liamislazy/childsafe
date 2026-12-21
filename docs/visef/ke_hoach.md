# Kế hoạch ViSEF 2026–2027 cho dự án ChildSafe

Viết ngày 21/12/2026. A = bạn, B = đồng đội. Điền tên thật vào, và **sửa kế hoạch này theo quyết định của nhóm**.
Đây là bản nháp do AI soạn. Thể lệ cấm AI làm thay phần cốt lõi (thiết kế, thu và xử lý dữ liệu, thử nghiệm, phân tích, kết luận), nên mọi quyết định trong đây là của nhóm.

## 1. Những điều phải biết

**Thể lệ:** Thông tư 84/2026/TT-BGDĐT, hiệu lực 30/9/2026. Tôi đọc qua bản trích trên web, nên **hãy đối chiếu bản PDF chính thức**.

- **Cách chấm:** 20 tiêu chí × 5 điểm = 100.

  | Nhóm | Nội dung | Điểm |
  |---|---|---|
  | I | Vấn đề | 10 |
  | II | Thiết kế, phương pháp | 15 |
  | III | Thực hiện, chế tạo và **kiểm tra** | 20 |
  | IV | Sáng tạo và tác động | 20 |
  | V | Trình bày (7 tiêu chí, gồm vấn đáp, hiểu biết, nêu hạn chế, tính độc lập) | 35 |

- **Bằng điểm:** xét nhóm III trước, rồi nhóm II. Nhóm III đang là điểm yếu nhất vì **chưa có số đo thử nghiệm thật**.
- **Tỉ lệ giải:** tối đa 60% dự án có giải, và phải đạt từ 50 điểm. Năm 2025–26 có 87/242 dự án (khoảng 36%) đạt giải Ba trở lên.
- **AI:**
  - Được dùng cho lập trình, phân tích, hình ảnh, soạn báo cáo, nhưng **phải khai báo**.
  - Cấm giấu việc dùng AI, cấm làm giả bằng chứng, và cấm để AI làm thay phần cốt lõi.
  - Repo có nhiều commit đồng tác giả với Claude: khai báo trung thực, không xóa lịch sử.
- **Nhật ký:** giáo viên hướng dẫn xác nhận ít nhất mỗi tháng một lần. **Không ghi lùi ngày.**
- **Hồ sơ:** cần trường phê duyệt kế hoạch, và có phiếu đồng ý bằng văn bản của người tham gia thử nghiệm.
- **Gian lận:** làm giả nhật ký hoặc dữ liệu thì bị hủy kết quả và cấm thi 1–2 năm.

**Hạn chót:** chưa tìm thấy ngày khai mạc chính thức. *Giả định* thi khoảng 20/3/2027 như năm ngoái, thì:

| Việc | Hạn (giả định) |
|---|---|
| Dừng thu thập dữ liệu (≥ 45 ngày trước khai mạc) | **3/2/2027** |
| Nộp hồ sơ (≥ 30 ngày trước) | **18/2/2027** |
| Tóm tắt công khai ≤ 300 từ, poster (≥ 15 ngày trước) | **5/3/2027** |

Tết Nguyên đán rơi vào khoảng 6/2/2027, ngay sau hạn dừng dữ liệu. Sau Tết gần như không còn thời gian quay thêm.

**Đối thủ gần nhất:** năm ngoái THPT chuyên Lê Hồng Phong được **giải Tư** với đề tài "cảnh báo một số tương tác nguy hiểm của trẻ em trong nhà qua camera an ninh". Giám khảo sẽ hỏi dự án mình khác gì, nên nhóm phải trả lời được bằng số đo, không chỉ bằng lời.

## 2. Câu hỏi nghiên cứu (nhóm tự chốt)

Gợi ý một câu: *"Kết hợp nhận diện người–tay–miệng–vật và thời gian lưu có bắt được sự kiện đưa vật nguy hiểm lên miệng tốt hơn cách chỉ đo khoảng cách tay–miệng, mà báo nhầm không nhiều hơn không?"*

Đo bằng `scripts/run_trials.py`. Công cụ này so hệ thống đầy đủ với mốc chỉ đo khoảng cách và 4 biến thể bỏ bớt thành phần, rồi báo:

- **tỉ lệ bắt được sự kiện,**
- **số lần báo nhầm mỗi giờ,**
- khoảng tin cậy 95% cho từng số.

Cỡ mẫu tham khảo: bắt được 48/60 sự kiện cho khoảng tin cậy 68–88%, còn 16/20 cho 58–92%. Vì vậy cần **ít nhất khoảng 60 sự kiện ở tập kiểm tra (test)**. Đây là cỡ mẫu gợi ý, nhóm cần tự xem lại.

## 3. Trạng thái mô hình (đo ngày 21/12, trên 1 video 24 giây chưa gán nhãn)

| Lỗi | Hiện trạng | Hướng sửa |
|---|---|---|
| Không thấy vật gần miệng | YOLO11s chỉ thấy vật ở 11 trong khoảng 330 dòng người–khung hình. Đổi sang m, ảnh 960 hay ngưỡng 0,25 chỉ lên 12–17. | Fine-tune YOLO trên ảnh webcam của chính nhóm cầm các đồ vật demo |
| Nhận nhầm loại vật | Cùng một video mà tên vật nhảy giữa kéo, bút, điện thoại, cà vạt | Như trên, kèm danh sách đồ vật demo cố định |
| Nhận nhầm trẻ em / người lớn | Chỉ đoán được khi thấy **toàn thân đứng thẳng**. Webcam đặt trên bàn chỉ thấy nửa người nên luôn "chưa rõ". | Khi demo đặt webcam xa, khoảng 2,5–3 m, cho thấy toàn thân. Có thể thêm tỉ lệ đầu/vai bằng mô hình pose. Chỉ kiểm tra với người lớn và búp bê. |

## 4. Lịch theo tuần và danh sách việc

### Tuần 0 (22–28/12): giấy tờ trước, code sau
- [ ] **A+B** hỏi giáo viên hướng dẫn:
  - Vòng trường hoặc thành phố còn nhận không? Nộp qua đơn vị nào (PTNK hay ĐHQG-HCM)? Hạn chót bao giờ?
  - Mức dùng AI như hiện tại có chấp nhận được không?
- [ ] **A** bắt đầu nhật ký nghiên cứu từ hôm nay: ngày, việc làm, kết quả, ai làm, có dùng AI không.
- [ ] **B** soạn kế hoạch thử nghiệm và phiếu đồng ý cho người lớn tham gia quay, xin trường duyệt **trước khi quay bất kỳ ai**.
- [ ] **A+B** chốt chính sách báo đỏ:
  - *Mọi vật không phải đồ ăn* (cách hiện tại, dễ báo nhầm khi uống nước, cầm đồ chơi),
  - hay *chỉ vật nguy hiểm đã biết* (dao, kéo, nĩa…).
  - Ghi lý do vào nhật ký. `run_trials.py` đo được cả hai cách.
- [ ] **A** chốt danh sách 8–10 đồ vật demo. Ví dụ: dao nhựa/dao cùn, kéo đầu tròn, nĩa, thìa, bút, điện thoại, đồ chơi nhỏ, chuối, bánh mì, cốc. Không dùng vật thật sự nguy hiểm khi đưa lên miệng.
- [ ] **A** mua hoặc mượn webcam USB và giá đỡ, chụp lại vị trí đặt máy.

### Tuần 1 (29/12–4/1): quay dữ liệu dev
- [ ] **B** viết giao thức quay. Mỗi clip 10–20 giây, một hành động:
  - **sự kiện nguy hiểm:** đưa vật lên miệng, giữ khoảng 1–2 giây,
  - **không phải sự kiện:** gãi mũi, ăn, uống, cầm vật mà không đưa lên miệng.
- [ ] **A+B** quay dev: 2 người lớn × 10 vật × khoảng 3 lần, cộng clip không phải sự kiện. Dùng app Camera của Windows (app ChildSafe không ghi video).
- [ ] **B** điền `videos.csv`: tên clip, split = dev, người quay, điều kiện ánh sáng, đã đồng ý. Điền `labels.csv`: thời điểm bắt đầu và kết thúc, nhãn, hành động.
- [ ] **A** chạy `run_trials.py --split dev` để lấy **số đo gốc trước khi sửa mô hình**, rồi ghi vào nhật ký.

### Tuần 2–3 (5–18/1): cải thiện mô hình, chỉ dùng tập dev
- [ ] **A** trích khung hình từ clip dev. Gán nhãn nháp bằng YOLO11m kèm SAM để tạo mask, rồi **sửa tay từng ảnh**.
- [ ] **A** fine-tune YOLO11s-seg trên Kaggle GPU với khung hình của các clip dev, chia train/val **theo clip**. Lưu kết quả ra thư mục mới.
- [ ] **A** so sánh trước và sau fine-tune bằng `run_trials.py --split dev`, đo tỉ lệ bắt được và báo nhầm mỗi giờ.
- [ ] **B** thử nhóm tuổi với webcam đặt xa thấy toàn thân. Ghi tỉ lệ người lớn bị đoán đúng là "người lớn", và có thử búp bê nếu có.
- [ ] **A+B** chọn ngưỡng **chỉ trên dev**. Đóng băng cấu hình ngày **18/1** và ghi mã hash cấu hình vào nhật ký.

### Tuần 4 (19–25/1): quay và chạy tập test
- [ ] **B** quay test với **người khác** (không ai đã quay ở dev), ở ít nhất 2 điều kiện ánh sáng, nhắm khoảng 60 sự kiện cùng clip không phải sự kiện.
- [ ] **A** chạy `run_trials.py --split test --final` **đúng một lần**. Kết quả kém hơn dev vẫn phải báo cáo trung thực.

### Tuần 5 (26/1–3/2): phân tích, dừng dữ liệu
- [ ] **A+B** tự phân tích:
  - bảng so sánh với mốc chỉ đo khoảng cách,
  - thành phần nào giúp nhiều nhất,
  - các ca sai: vì sao sai, xảy ra ở điều kiện nào.
- [ ] **B** viết phần hạn chế: chưa thử trên trẻ thật, ngưỡng tuổi chưa hiệu chỉnh, góc camera, số vật có hạn.
- [ ] **3/2: dừng thu thập dữ liệu.**

### Sau Tết (khoảng 10–18/2): hồ sơ
- [ ] **B** viết báo cáo, phần khai báo AI, tóm tắt ≤ 300 từ.
- [ ] **A** ghi lại cấu hình, mã hash và cách chạy lại kết quả.
- [ ] Giáo viên xác nhận nhật ký. **Nộp hồ sơ trước 18/2.**

### 19/2–5/3: poster và luyện thi
- [ ] **A+B** quyết định có cần cập nhật poster bằng số đo thật không. Poster hiện đã đóng băng, nên đây là quyết định của nhóm.
- [ ] **A** chuẩn bị demo:
  - webcam USB, các vật demo, đặt sẵn chế độ `--no-age-filter` khi người lớn đóng vai trẻ,
  - **video dự phòng** quay sẵn phòng khi máy lỗi.
- [ ] **A+B** luyện vấn đáp. Cả hai phải tự giải thích được mọi phần: YOLO, MediaPipe, luật cảnh báo, cách chia dữ liệu theo nhóm ảnh gốc, cách đo, hạn chế.
- [ ] **A+B** chuẩn bị câu trả lời cho "Khác gì dự án Lê Hồng Phong?": đưa số đo, so với mốc chỉ đo khoảng cách, nêu việc xử lý trên máy và không ghi video.

## 5. Chia việc

- **A (kỹ thuật):** mô hình, chạy đo, demo.
- **B (thí nghiệm và hồ sơ):** giao thức, quay, gán nhãn, giấy tờ, báo cáo.

Giám khảo chấm tính độc lập và mức hiểu bài **của cả hai người**. Mỗi tuần hai bạn giảng lại cho nhau phần mình làm, và ghi việc đó vào nhật ký.

## 6. Rủi ro

| Rủi ro | Cách giảm |
|---|---|
| Vòng chọn đã đóng | Hỏi giáo viên ngay trong tuần 0 |
| Fine-tune không cải thiện | Vẫn báo cáo trung thực; đó cũng là một phát hiện |
| Báo nhầm nhiều khi dùng chính sách "mọi vật" | Đo cả hai chính sách, chọn dựa trên dev |
| Máy lỗi khi demo | Video dự phòng; demo chạy offline, không cần Wi-Fi |
| Giám khảo hỏi về AI | Khai báo rõ; tự viết lại và giải thích được phần cốt lõi |

## 7. Đạo đức

- Không quay trẻ em thật. Chỉ người lớn đóng vai và búp bê.
- App xử lý trên máy, không ghi video. Clip thử nghiệm do nhóm quay bằng app Camera thì để ngoài Git và xóa theo hạn đã ghi trong phiếu đồng ý.
