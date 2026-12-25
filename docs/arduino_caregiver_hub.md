# Hộp báo động & xác nhận vật lý cục bộ (Arduino Caregiver Hub)

Phụ kiện phần cứng tùy chọn (kênh cảnh báo số 2 song song với điện thoại phụ huynh) giúp **ChildSafe hoạt động tin cậy ngay cả khi mất Wi-Fi, điện thoại hết pin/tắt chuông hoặc người chăm sóc lớn tuổi không quen thao tác điện thoại**.

- **Phạm vi an toàn:** Hộp cắm vào laptop chạy ChildSafe đặt tại **bàn người chăm sóc / khu bếp** (xa trẻ em), **không** chứa linh kiện nhỏ trong tầm với của trẻ và **không** làm xê dịch vị trí 2 camera đã hiệu chuẩn.

---

## 1. Danh mục linh kiện (tận dụng bộ Arduino phòng STEM trường)

| Linh kiện | Số lượng | Ghi chú |
|---|---:|---|
| Arduino Uno R3 hoặc Arduino Nano (+ cáp USB) | 1 | Cắm trực tiếp cổng USB laptop |
| Đèn LED 5mm (1 Xanh lá, 1 Vàng, 1 Đỏ) | 3 | Báo đúng 4 trạng thái hệ thống |
| Điện trở 220 Ω (hoặc 330 Ω) | 3 | Hạn dòng cho 3 đèn LED |
| Còi buzzer 5V (active buzzer; nếu dùng passive đặt `PASSIVE_BUZZER = true` trong `.ino`) | 1 | Kêu nhịp khi `DANGER`, tự tắt khi bấm nút ACK |
| Nút nhấn 2 chân / 4 chân (tactile button) | 1 | Nút vật lý *"Tôi đã xử lý / ACK"* |
| Breadboard + dây cắm jumper | 1 bộ | Lắp trong 10 phút, không cần hàn |

## 2. Sơ đồ đấu chân (Arduino Uno / Nano)

| Chân Arduino | Linh kiện nối tới | Ý nghĩa trạng thái |
|---|---|---|
| **D4** | Điện trở 220 Ω → chân dài (+) **LED Xanh** → GND | Chỉ sáng khi `NORMAL` **và** `OBSERVABLE` (không tô xanh khi mất mặt/bị che) |
| **D5** | Điện trở 220 Ω → chân dài (+) **LED Vàng** → GND | Sáng liên tục: `CAUTION`; Nhấp nháy chậm 1 Hz: `UNOBSERVABLE` |
| **D6** | Điện trở 220 Ω → chân dài (+) **LED Đỏ** → GND | Sáng liên tục + còi nhịp: `DANGER` |
| **D7** | Chân (+) **Còi Buzzer** → GND | Kêu ngắn khi vào `CAUTION`; kêu nhịp khi `DANGER` (tắt ngay khi bấm D2) |
| **D2** | **Nút nhấn ACK** → GND *(dùng `INPUT_PULLUP` nội)* | Bấm 1 cái để tắt còi và ghi thời gian xác nhận `ACK` vào `hardware_delivery.csv` |
| **GND** | Đường âm chung của 3 LED, còi và 1 chân nút nhấn | Nối mass chung |

## 3. Giao thức Serial (115200 baud, 8N1)

- **Laptop → Arduino (1 ký tự ASCII):**
  - `N`: Bình thường & đang quan sát được (`normal` + `observable`) → LED Xanh sáng.
  - `U`: Chưa quan sát được (`unobservable` / mất mặt / che ống kính) → LED Xanh tắt, LED Vàng nhấp nháy.
  - `C`: Chú ý (`caution`) → LED Vàng sáng, kêu 1 tiếng ngắn.
  - `D`: Nguy hiểm (`danger`) → LED Đỏ sáng + còi kêu nhịp cho đến khi hết nguy hiểm hoặc người chăm sóc bấm nút **D2**.
  - `F`: Cảnh báo mất kết nối kênh điện thoại Web Push → LED Đỏ + Vàng nháy luân phiên.
  - `H`: Nhịp kiểm tra sống (*heartbeat* mỗi 3 giây). Nếu quá **10 giây** không nhận được `H` (laptop treo/tắt app), Arduino tự chuyển chế độ **watchdog** nháy Vàng–Đỏ để báo người chăm sóc biết hệ thống đã dừng giám sát.
  - `T`: Tự kiểm tra 1 giây (quét 3 đèn + 1 tiếng còi).
- **Arduino → Laptop:** `READY:CHILDSAFE_HUB_V1`, `ACK`, `PONG`, `WATCHDOG_TIMEOUT`.

## 4. Cách nạp code & chạy với ChildSafe

1. Mở [arduino_caregiver_hub.ino](../../hardware/arduino_caregiver_hub/arduino_caregiver_hub.ino) bằng **Arduino IDE**, chọn đúng board (`Arduino Uno` hoặc `Arduino Nano`) và cổng COM rồi bấm **Upload**.
2. Cài thư viện giao tiếp cổng nối tiếp (1 lần duy nhất):
   ```powershell
   .venv\Scripts\pip install pyserial
   ```
3. Chạy Web Demo hoặc phiên thực nghiệm mù kèm cờ `--arduino-port`:
   ```powershell
   # Tự động tìm cổng Arduino (hoặc chỉ định thẳng COM3 / COM4)
   .venv\Scripts\python scripts\web_demo.py --no-age-filter --arduino-port auto

   # Hoặc chạy trong phiên đo mù live_eval_session.py (tự ghi hardware_delivery.csv)
   .venv\Scripts\python scripts\live_eval_session.py --id dev_s1_01 --split dev --subject S1 `
       --condition dim_table --kind adult --consent-confirmed --cam1 0 --cam2 1 --arduino-port auto
   ```
4. Không có phần cứng thật vẫn có thể kiểm tra logic bằng `--arduino-port sim` (giả lập trong bộ nhớ).
