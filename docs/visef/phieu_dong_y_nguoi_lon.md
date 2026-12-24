# Bản thông tin & Phiếu đồng ý tham gia thử nghiệm (Người lớn tự nguyện)

**Dự án nghiên cứu khoa học kỹ thuật (ViSEF 2026–2027):** ChildSafe — Nguyên mẫu thị giác máy tính đa góc nhìn hỗ trợ cảnh báo sớm hành vi đưa vật nguy cơ lại gần vùng miệng  
**Nhóm thực hiện:** Khoa & Lâm (kèm giáo viên hướng dẫn tại trường)  
**Mã chủ thể ẩn danh (do nhóm cấp, không ghi tên vào file dữ liệu):** `S_____`  
**Nhóm dữ liệu sử dụng:** `[ ] Tập tinh chỉnh (dev)` &nbsp;&nbsp; `[ ] Tập kiểm thử độc lập (test)` *(mỗi người chỉ thuộc đúng 1 tập)*

---

## 1. Mục đích và quy trình buổi thử nghiệm

Bạn được mời tham gia buổi thử nghiệm phần mềm **ChildSafe** trong vai trò người lớn diễn lại một số động tác sinh hoạt thường ngày và động tác cầm đạo cụ an toàn đưa lại gần vùng miệng trước 1–2 webcam cố định.

- **Thời lượng dự kiến:** khoảng 10–25 phút (có thể nghỉ bất cứ lúc nào).
- **Đạo cụ sử dụng:** chỉ dùng **đạo cụ mềm, đầu tù, kích thước lớn không thể nuốt** (ví dụ: thìa/nĩa nhựa tròn, kéo nhựa tù, bút đậy nắp lớn, cốc nước, đồ ăn thật, điện thoại). **Tuyệt đối không dùng dao/kéo sắc, không dùng pin cúc, đồng xu hay vật nhỏ dễ nuốt.**
- **Quy tắc an toàn:** Mọi động tác đưa đạo cụ lại gần miệng đều **dừng cách môi vài centimet**, không ngậm đạo cụ vào miệng và không chạy/di chuyển nhanh khi cầm vật dài.

## 2. Cam kết bảo vệ dữ liệu cá nhân & quyền riêng tư

Thực hiện theo tinh thần **Luật Bảo vệ dữ liệu cá nhân 91/2025/QH15** và **Quy chế thi KHKT cấp quốc gia (Thông tư 84/2026/TT-BGDĐT)**:

1. **Không lưu video và không lưu ảnh khuôn mặt:** Hình ảnh từ webcam chỉ được xử lý tạm thời trong bộ nhớ RAM của máy tính chạy tại chỗ và bị hủy ngay sau từng khung hình. Không gửi hình ảnh/video lên mạng Internet hay máy chủ bên thứ ba.
2. **Dữ liệu duy nhất được lưu trữ:** Các tệp số liệu định lượng (`log_su_kien.csv`, `nhan.csv`, `features_cam*.csv`, `delivery.csv`, `summary.json`) gồm dấu thời gian, khoảng cách chuẩn hóa, tên vật, mức cảnh báo và mã chủ thể ẩn danh (`S1`, `S2`...). Không lưu họ tên thật trong bộ dữ liệu.
3. **Mục đích sử dụng:** Số liệu tổng hợp chỉ dùng cho báo cáo nghiên cứu khoa học dự thi ViSEF và trình bày trước hội đồng giám khảo.
4. **Quyền tự nguyện và rút lui:** Việc tham gia là hoàn toàn tự nguyện. Bạn có quyền từ chối tham gia, dừng buổi thử ngay lập tức hoặc yêu cầu xóa toàn bộ tệp số liệu gắn với mã chủ thể của mình mà không cần nêu lý do và không chịu bất kỳ ảnh hưởng nào.

## 3. Xác nhận đồng ý của người tham gia (từ đủ 18 tuổi trở lên)

Tôi xác nhận rằng:
- [ ] Tôi từ đủ 18 tuổi trở lên, đã đọc hiểu mục đích, quy trình an toàn và cam kết không lưu hình ảnh/video của buổi thử nghiệm.
- [ ] Tôi đã được giải đáp mọi thắc mắc và hiểu rõ quyền dừng tham gia bất cứ lúc nào.
- [ ] Tôi tự nguyện đồng ý tham gia buổi thử nghiệm với tư cách chủ thể ẩn danh theo các điều kiện nêu trên.

| Người tham gia tự nguyện | Đại diện nhóm nghiên cứu |
|---|---|
| Họ và tên: ....................................................... | Họ và tên: ....................................................... |
| Ngày ký: ....../....../202.... | Ngày ký: ....../....../202.... |
| Chữ ký: ........................................................... | Chữ ký: ........................................................... |

---

*Lưu ý quản lý hồ sơ cho nhóm:* Lưu bản giấy có chữ ký này trong bìa hồ sơ nghiên cứu riêng, **không đưa ảnh chụp phiếu có họ tên thật vào kho mã GitHub công khai**. Khi chạy công cụ thu dữ liệu (`scripts/live_eval_session.py`), chỉ truyền mã ẩn danh `--subject S1` cùng cờ `--consent-confirmed` sau khi phiếu đã được ký.
