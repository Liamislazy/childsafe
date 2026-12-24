# Phiếu tham vấn chuyên môn nhi khoa — Dự án ChildSafe (ViSEF)

*Bản ngắn gọn gửi bác sĩ chuyên khoa Nhi (Bệnh viện Nhi Đồng 1) xin ý kiến cố vấn học thuật về danh mục vật nguy cơ, ngưỡng thời gian phản ứng và quy trình thử nghiệm an toàn không dùng trẻ em.*

---

## 1. Tóm tắt ngắn về hệ thống (để bác sĩ nắm phạm vi)

- **Mục tiêu:** Nguyên mẫu thị giác máy tính chạy cục bộ trên laptop (2 camera cố định đặt quanh khu vực chơi → xử lý trong RAM, không lưu video → gửi cảnh báo tới điện thoại người chăm sóc) nhằm **hỗ trợ người chăm sóc chú ý sớm** khi trẻ đưa vật nguy cơ lại gần miệng hoặc cầm vật sắc.
- **Giới hạn tuyên bố rõ:** Không thay thế người lớn giám sát; không phát hiện được hành động đã nuốt/hóc hay chất lỏng đựng bên trong chai/cốc; chưa thử nghiệm trên trẻ em (chỉ thử trên mô hình và người lớn tự nguyện với đạo cụ mềm/tù).

## 2. Bảng phân mức cảnh báo hiện tại nhóm đang áp dụng (`configs/default.yaml`)

| Mức hiện tại | Nhóm vật khi ở gần miệng | Ghi chú cơ sở hiện có của nhóm |
|---|---|---|
| **Không báo** | `cup` (cốc), `bowl` (tô), `tie` (cà vạt/khăn cổ); đồ nội thất cỡ lớn ($\ge 2,5\times$ bề rộng mặt) | Dùng ăn uống hằng ngày hoặc quá lớn để ngậm (nhưng camera không biết chất bên trong cốc/chai). |
| **CHÚ Ý trên màn hình (không rung điện thoại)** | 10 loại đồ ăn mềm phổ thông (`banana`, `apple`, `sandwich`, `orange`, `broccoli`, `carrot`, `hot dog`, `pizza`, `donut`, `cake`), `spoon` (muỗng), `bottle` (chai), `wine glass` (ly thủy tinh), `teddy bear` (thú bông), `book` (sách) | Tránh báo ồn liên tục trong bữa ăn; vẫn giữ CHÚ Ý vì đồ ăn/chai/ly/cúc thú bông vẫn tiềm ẩn rủi ro. |
| **NGUY HIỂM (báo ngay cả khi chỉ cầm trên tay)** | `knife` (dao), `scissors` (kéo); riêng `fork` (nĩa) cầm tay báo CHÚ Ý, sát miệng báo NGUY HIỂM | Nguy cơ cắt/đâm trực tiếp. |
| **NGUY HIỂM khi sát miệng** | Mọi vật khác không nằm trong nhóm miễn trừ: vật dài (`pen`, `pencil`, `chopsticks`, `toothbrush`), vật nhỏ/pin (`coin`, `button_battery`, `marble`, `small_toy_piece`), đồ điện tử (`remote`, `cell phone`, `clock`), bóng (`sports ball`), và nhóm **thức ăn cứng/tròn dễ hóc** (`grape`, `cherry`, `lychee`, `longan`, `rambutan`, `peanut`, `almond`, `popcorn`, `candy`, `jelly`, `meatball`...) | Nhóm đồ dễ hóc đường thở, bỏng thực quản do pin cúc, hoặc đâm hầu họng khi ngã ngậm vật dài. |

## 3. Năm câu hỏi ngắn xin ý kiến bác sĩ

### Câu 1 — Danh mục vật ưu tiên từ thực tế cấp cứu tại Việt Nam
Trong thực tế tiếp nhận trẻ dưới 3–5 tuổi tại Bệnh viện Nhi Đồng 1:
- Những nhóm dị vật **đường thở / tiêu hóa / chấn thương miệng** nào thường gặp nhất tại gia đình Việt Nam mà bảng trên còn thiếu hoặc xếp chưa đúng mức (ví dụ: thạch rau câu, hạt nhãn/vải/chôm chôm, thuốc viên, nắp chai, kẹp tóc, tăm bông, đũa, đồ chơi nam châm, pin cúc...)?
- Với nhóm hiện đang để **CHÚ Ý không báo điện thoại** (`bottle`, `wine glass`, `spoon`, `teddy bear`, `book`, `hot dog`, `carrot` sống...), bác sĩ khuyên nên **nâng mục nào lên NGUY HIỂM** (ví dụ: cà rốt sống/xúc xích tròn dễ hóc, ly thủy tinh dễ vỡ, hay giữ nguyên để tránh làm người chăm sóc "nhờn" cảnh báo)?

### Câu 2 — Khung thời gian phản ứng thực tế của phụ huynh
Hiện phần mềm cần vật ở sát miệng liên tục **0,4 giây** mới lên NGUY HIỂM, và ước tính tổng thời gian từ lúc đưa vật lại gần miệng đến khi điện thoại người chăm sóc hiện thông báo là khoảng **1,5–3,0 giây** (nếu người chăm sóc ở phòng kế bên hoặc đang quay lưng).
- Theo kinh nghiệm lâm sàng, khoảng trễ **1,5–3,0 giây** có hữu ích cho tình huống nào (ví dụ: trẻ cầm ngậm kéo dài, đưa vật sắc/đồ chơi vào miệng) và **không đủ nhanh** cho tình huống nào (ví dụ: nuốt nhanh dị vật tròn/pin cúc)? Nhóm nên ghi giới hạn này trong báo cáo thế nào cho chính xác?

### Câu 3 — Cân bằng giữa bỏ sót và "mệt mỏi cảnh báo" (alert fatigue)
Nếu hệ thống đặt ngưỡng quá nhạy, mỗi giờ chăm trẻ báo nhầm nhiều lần sẽ khiến phụ huynh tắt ứng dụng.
- Theo bác sĩ, với một công cụ **hỗ trợ nhắc chú ý** tại nhà (không phải thiết bị y tế), ngưỡng báo nhầm tối đa bao nhiêu lần/giờ là chấp nhận được để phụ huynh không bỏ dùng, và ưu tiên tuyệt đối không được bỏ sót nhóm vật nào?

### Câu 4 — Thông điệp cảnh báo an toàn cho người chăm sóc
Khi cảnh báo vang lên trên điện thoại, nhóm chỉ nên ghi câu nhắc hành động gì để **tránh gây hoảng loạn** hoặc khiến phụ huynh có phản xạ sai (ví dụ: giật mạnh vật sắc làm rách miệng, hoặc móc họng mù khi nghi trẻ đã ngậm dị vật)?

### Câu 5 — Xác nhận đạo đức thử nghiệm không dùng trẻ em
Vì lý do an toàn và bảo vệ dữ liệu trẻ em, toàn bộ kiểm thử trước vòng thi quốc gia của nhóm chỉ thực hiện trên **đầu mô hình** và **người lớn tự nguyện có phiếu đồng ý bằng văn bản**, sử dụng **đạo cụ mềm/tù và dừng trước miệng** (tuyệt đối không thử với trẻ thật, không lưu video).
- Bác sĩ có khuyến nghị bổ sung gì về ranh giới kết luận trong báo cáo (những điểm **không được suy rộng** từ người lớn sang trẻ 1–4 tuổi, như tốc độ tay, tỉ lệ đầu/tay, thói quen bò/cúi mặt)?

---

## 4. Ghi nhận ý kiến chuyên môn (phần bác sĩ điền hoặc nhóm ghi biên bản và xin xác nhận)

- **Họ tên bác sĩ cố vấn:** ...........................................................................
- **Chức vụ / Khoa / Đơn vị:** .....................................................................
- **Ngày tham vấn:** ....../....../202....   **Hình thức:** [ ] Trực tiếp  [ ] Trực tuyến / Tin nhắn
- **Tóm tắt góp ý chính:**
  1. .......................................................................................................
  2. .......................................................................................................
  3. .......................................................................................................
- **Xác nhận (nếu đồng ý ghi nhận trong mục Lời cảm ơn / Tham vấn chuyên môn của hồ sơ ViSEF):**
  - [ ] Đồng ý ghi nhận vai trò tham vấn góp ý chuyên môn (không chịu trách nhiệm kiểm định thiết bị y tế).
  - Chữ ký / Xác nhận: .................................................
