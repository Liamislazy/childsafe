# Bảng theo dõi hoàn thiện thủ tục, in 3D và tập `test` (`31/12/2026 → 09/01/2027`)

*Mốc cứng ViSEF: **03/01** khóa mã/model/cấu hình · **04–06/01** thu tập `test` độc lập · **07–08/01** chấm `test` đúng 1 lần · **09/01** dừng nghiên cứu · **≤ 12/01** nộp trường · **≤ 15/01** nộp Bộ.*

---

## 1. Tham vấn chuyên môn Nhi khoa (Đã hoàn tất ngày 31/12/2026)

- **Bác sĩ cố vấn:** BS. Nguyễn Thụy Minh Thư, Bộ môn Nhi khoa, Đại học Y Dược TP. Hồ Chí Minh.
- **Trạng thái:** `[x]` Đã nhận phiếu góp ý có chữ ký xác nhận ngày 31/12/2026 (bản PDF có chữ ký lưu cục bộ trong hồ sơ nộp ViSEF, không đẩy công khai lên GitHub).
- **Xác nhận ghi tên trong hồ sơ ViSEF:** Đã đồng ý ghi nhận vai trò tham vấn góp ý chuyên môn (không chịu trách nhiệm kiểm định thiết bị y tế).
- **5 nội dung đã áp dụng vào cấu hình, giao diện và báo cáo trước mốc khóa 03/01:**
  1. **Danh mục vật:** xác nhận bảng phân mức đã sắp xếp đúng thứ tự; đã nâng `wine glass` (ly thủy tinh dễ vỡ) từ `CHÚ Ý` lên `NGUY HIỂM` trong `configs/default.yaml`, `labels.py`, `index.html`, `docs/phan_loai_vat.md`.
  2. **Ngưỡng báo nhầm (alert fatigue):** tối đa `3 lần/giờ` để làm mốc đánh giá tập `dev` và `test`.
  3. **Khung trễ 1,5 đến 3,0 giây:** hữu ích cho vật lớn dễ gây chảy máu (kéo dài, ly thủy tinh), không đủ nhanh cho dị vật đường thở nhỏ dễ nuốt; đã bổ sung khuyến cáo phụ huynh luôn sắp xếp đồ đạc và chọn đồ chơi phù hợp.
  4. **Thông điệp cảnh báo an toàn:** đã áp dụng câu "Trẻ có thể đang cầm vật nguy hiểm" vào `caregiver_action` và nội dung thông báo điện thoại.
  5. **Ranh giới không suy rộng từ người lớn sang trẻ 1 đến 4 tuổi:** thói quen bò, chiều cao dưới 1 m, tỉ lệ đầu/thân trẻ em 1/3 đến 1/4 so với người lớn 1/6 đến 1/7 (ghi thẳng vào phần Giới hạn nghiên cứu của báo cáo).

---

## 2. Đặt in 3D vỏ hộp ESP32 (`ChildSafeCase\V3`)

- **Gói gửi xưởng in:** `C:\Users\admin\Documents\Python\NCKH\ChildSafeCase\V3\ChildSafe_V3.zip` (gồm `ChildSafe_Base.stl` `136 × 106 × 32 mm` và `ChildSafe_Top.stl` `136 × 121,98 × 57,03 mm` — đã kiểm tra `watertight = True`, không lỗi mặt tam giác).
- **Thông số dặn xưởng in:** PLA hoặc PETG · đầu phun `0,4 mm` · lớp `0,2 mm` · `4` vòng thành · infill `20%` · bật bridge, **tắt support** · giữ nguyên hướng STL, in tỉ lệ **100%**.
- **Checklist trước khi gửi & khi nhận vỏ:**
  - `[ ]` Đối chiếu nhanh tâm nắp nút đỏ thật trên bo `25 × 21 mm` (3 chân sang phải: cách mép trái `10 mm`, mép trên `11 mm` như trang 1 `ChildSafe_V3.pdf`).
  - `[ ]` Đã đặt xưởng in (mục tiêu gửi **31/12–01/01**, nhận hàng trước **05/01**).
  - `[ ]` Đã mua bộ ốc vít & dây rút: `4× M3×35 mm` (đóng vỏ), `4× M2×6 mm` + long đền (nút ACK), `4× M2×4 mm` + đệm cách điện (OLED), dây rút nhựa nhỏ.
  - `[ ]` Lắp mạch ESP32 vào vỏ, thử nhấn nhả nút ACK + kiểm cổng USB-C + test MQTT/USB-Serial.

---

## 3. Danh sách & lịch thu tập `test` độc lập (`04–06/01/2027`)

> **Quy tắc bắt buộc (kiểm toán tự động bởi `pool_live_eval.py`):**
> 1. **TUYỆT ĐỐI KHÔNG trùng người với tập `dev`** (Khoa và Lâm chỉ thuộc `dev`, không đưa vào bảng dưới).
> 2. Mọi người tham gia đều **≥ 18 tuổi** và đã ký `docs/visef/ban_in/phieu_dong_y_nguoi_lon.pdf` **TRƯỚC** khi bấm quay.
> 3. Chỉ lưu mã ẩn danh (`T1`, `T2`...), **không lưu video/ảnh**; tổng thời lượng âm tính gán nhãn mù toàn tập đạt **≥ 60 phút** (khoảng **12–15 phút/người × 5 người**).
> 4. Mọi phiên `test` dùng **đúng 1 commit đã khóa ngày 03/01**, **đúng 1 checkpoint**, **đúng 1 cấu hình** (không sửa mã hay ngưỡng trong suốt `04–06/01`).

| Mã ẩn danh | Ngày/giờ hẹn (04–06/01) | Đã ký phiếu đồng ý | Kịch bản chính (12–15 phút/người) | Đã chạy `live_eval_session.py --split test` | Phút âm tính ghi nhận |
| --- | --- | --- | --- | --- | --- |
| `T1` | `__/01 — __:__` | `[ ]` | Đưa vật tù lên miệng + ăn uống + chồng hình xa 20–40 cm + sinh hoạt | `[ ]` | `___ phút` |
| `T2` | `__/01 — __:__` | `[ ]` | Đưa vật tù lên miệng + ăn uống + chồng hình xa 20–40 cm + quay mặt | `[ ]` | `___ phút` |
| `T3` | `__/01 — __:__` | `[ ]` | Đưa vật tù lên miệng + uống cốc/chai + gãi mặt/chống cằm + chồng hình | `[ ]` | `___ phút` |
| `T4` | `__/01 — __:__` | `[ ]` | Đưa vật tù lên miệng + ăn uống + ánh sáng hơi dịu/nghiêng góc | `[ ]` | `___ phút` |
| `T5` | `__/01 — __:__` | `[ ]` | Đưa vật tù lên miệng + ăn uống + chồng hình xa + thử điện thoại/ESP32 | `[ ]` | `___ phút` |
| `T6` *(dự phòng)* | `__/01 — __:__` | `[ ]` | Dự phòng nếu 1 người hủy hẹn hoặc cần bù đủ ≥ 60 phút âm tính | `[ ]` | `___ phút` |

---

## 4. Thử nghiệm phụ huynh trên điện thoại thật (`01–03/01`)

- **Bảng kiểm cầm tay:** `docs/visef/ban_in/phieu_thu_phu_huynh_dien_thoai.pdf`.
- `[ ]` Đã thử với ít nhất 1–2 phụ huynh / người lớn tuổi (quét QR liên kết điện thoại, nhận cảnh báo khi ở phòng khác, kiểm tra độ trễ trong `delivery.csv` song song với `hardware_delivery.csv` của hộp ESP32).
