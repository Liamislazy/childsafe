# Phiếu thử nghiệm thực tế với phụ huynh / người lớn tuổi (Liên kết & nhận cảnh báo điện thoại)

*Dùng để kiểm chứng quy trình liên kết điện thoại (`docs/phone_alerts.md`) và đo thời gian nhận – phản hồi cảnh báo thực tế của người chăm sóc thật (phụ huynh, ông bà).*

---

## 1. Thông tin buổi thử (ẩn danh)

- **Mã người thử:** `CG_____` (ví dụ `CG1`, `CG2`...) &nbsp;|&nbsp; **Ngày thử:** ....../....../202....
- **Nhóm người dùng:** `[ ] Phụ huynh (25–45 tuổi)` &nbsp; `[ ] Người lớn tuổi / ông bà (>55 tuổi)`
- **Thiết bị điện thoại:** Hãng/dòng máy: .............................. &nbsp;|&nbsp; Hệ điều hành: `[ ] Android` `[ ] iPhone (iOS)`
- **Trình duyệt đã mở link:** `[ ] Chrome` `[ ] Safari` `[ ] Mở từ Zalo/Messenger (bị chặn?)` `[ ] Khác: .........`
- **Mạng kết nối:** `[ ] Wi-Fi gia đình` `[ ] 4G/5G`

## 2. Phần A — Đo độ dễ sử dụng của quy trình liên kết 3 bước (không làm hộ, chỉ đứng quan sát)

*Quy tắc: Đưa laptop đang mở màn hình hướng dẫn liên kết cho người dùng tự thao tác. Chỉ can thiệp hỗ trợ khi người dùng bí quá 60 giây hoặc bấm nhầm, và phải ghi lại đúng chỗ vướng.*

| Bước | Thời gian tự làm (giây) | Tự làm được không? | Ghi chú chỗ vướng thực tế (nếu có) |
|---|---:|---|---|
| **Bước 1:** Quét mã QR / mở trang trên điện thoại | | `[ ] Tự làm` `[ ] Cần nhắc` `[ ] Phải làm hộ` | |
| **Bước 2:** Bấm cấp quyền nhận thông báo *(với iPhone: thêm vào Màn hình chính trước)* | | `[ ] Tự làm` `[ ] Cần nhắc` `[ ] Phải làm hộ` | |
| **Bước 3:** Nhận được thông báo thử nghiệm đầu tiên | | `[ ] Tự làm` `[ ] Cần nhắc` `[ ] Phải làm hộ` | |
| **Tổng thời gian hoàn tất liên kết** | **........ giây** | `[ ] Thành công` `[ ] Thất bại` | |

**Các trục trặc đời thực cần đánh dấu (nếu xảy ra):**
- [ ] Quét QR bằng **Zalo** mở trình duyệt trong app nên không hiện nút cấp quyền thông báo.
- [ ] Điện thoại đang bật **Không làm phiền / Im lặng / Tiết kiệm pin** nên không rung/kêu.
- [ ] **iPhone** bắt buộc *Chia sẻ → Thêm vào Màn hình chính* gây lúng túng.
- [ ] Khó đọc chữ nhỏ hoặc chưa hiểu nút **"Đã xem / Tôi xử lý"**.
- [ ] Khác: ...................................................................................................................

## 3. Phần B — Đo nhận và xác nhận cảnh báo thật (`delivery.csv`)

*Thực hiện trong phiên thử có 3–5 lần cảnh báo thật (khi người chăm sóc đang cầm điện thoại hoặc để điện thoại trên bàn ở khoảng cách 2–5 m / phòng kế bên).*

- **Mã phiên tương ứng (`session_id`):** `......................................`
- **Số cảnh báo gửi từ laptop:** `.......`
- **Số cảnh báo hiện trên điện thoại (`seen`):** `.......` &nbsp;|&nbsp; Trung vị / p90 `seen_after_s` (lấy từ `delivery.csv`): `...... s / ...... s`
- **Số cảnh báo được bấm xác nhận (`ack`):** `.......` &nbsp;|&nbsp; Trung vị / p90 `acked_after_s`: `...... s / ...... s`
- **Kiểm tra nhắc lại (khi cố tình không bấm trong 30 s):** `[ ] Có nhắc lại đúng hạn` `[ ] Không thấy nhắc` `[ ] Chưa thử`
- **Kiểm tra báo mất liên lạc (heartbeat khi tắt/rút mạng laptop):** `[ ] Báo đúng` `[ ] Không báo` `[ ] Chưa thử`

## 4. Phần C — 5 câu hỏi phản hồi nhanh của người chăm sóc (chấm 1–5 và ghi nguyên văn góp ý)

*(1 = Rất khó / Rất phiền, 5 = Rất dễ / Rất rõ ràng)*

1. **Mức độ dễ tự cài đặt / quét QR để nhận cảnh báo:** `[1] [2] [3] [4] [5]`
2. **Độ rõ ràng của chữ và màu sắc trên thông báo điện thoại:** `[1] [2] [3] [4] [5]`
3. **Bạn có biết ngay cần làm gì khi nhận thông báo không?** `[1] [2] [3] [4] [5]`
4. **Nếu một buổi trông bé có khoảng 1–2 lần báo nhầm, mức độ chấp nhận của bạn:** `[1] [2] [3] [4] [5]`
5. **Bạn góp ý sửa 1 điểm gì trước tiên để dễ dùng hơn trong gia đình?**
   > ...............................................................................................................................
   > ...............................................................................................................................
