# Hộp cảnh báo ESP32 chế độ kép (MQTT nội bộ qua LAN + dự phòng USB-Serial)

Tài liệu hướng dẫn lắp ráp, nạp firmware và chạy **hộp cảnh báo phần cứng ESP32** song song với điện thoại phụ huynh cho dự án **ChildSafe (ViSEF 2026–2027)**.

> **Vị trí lắp đặt an toàn:** Hộp cảnh báo đặt tại **bàn làm việc hoặc bếp của người chăm sóc**, cách xa khu vực trẻ chơi; **không** đặt gần trẻ để tránh nguy cơ trẻ cầm nắm, kéo dây hay ngậm linh kiện nhỏ.

---

## 1. Tại sao chọn chế độ kép MQTT nội bộ + dự phòng USB-Serial?

- **Kênh chính — MQTT nội bộ qua Wi-Fi LAN (không cần Internet, không gửi ảnh ra ngoài):** Cho phép đặt hộp cảnh báo ở phòng khác/bàn bếp cách laptop vài mét. Chỉ truyền chuỗi trạng thái ngắn (`N`/`U`/`C`/`D`/`F`), lý do và sự kiện nhấn nút `ACK`; không truyền ảnh hay video.
- **Kênh dự phòng tức thời — USB-Serial (115200 baud):** Nếu Wi-Fi phòng thi ViSEF bị nghẽn hoặc mất kết nối, chỉ cần cắm dây USB-C vào laptop (hoặc chạy đồng thời cả hai): máy chủ Python tự động chuyển trạng thái qua USB-Serial, còn firmware ESP32 không bao giờ bị treo bởi vòng lặp kết nối Wi-Fi.
- **Không cần cài Mosquitto bắt buộc:** Khi truyền `--mqtt-broker auto`, ChildSafe tự khởi chạy sẵn một **MQTT 3.1.1 broker nội bộ gọn nhẹ** bằng thư viện chuẩn Python ngay trên laptop (cổng `1883`), đồng thời vẫn tương thích hoàn toàn với **Eclipse Mosquitto** nếu nhóm muốn dùng broker rời (`--mqtt-broker 127.0.0.1`).

---

## 2. Sơ đồ đấu nối (ESP32 DevKit V1 — 30 chân CP2102, logic 3,3V)

Chọn các chân GPIO an toàn bên trái mạch (tránh toàn bộ chân boot `0, 2, 5, 12, 15` và chân chỉ đọc `34–39`):

| Linh kiện | Chân trên ESP32 DevKit V1 / LuaNode32 | Ghi chú kỹ thuật |
|---|---|---|
| LED Xanh lá *(Bình thường & đang quan sát)* | `GPIO 25` → điện trở `220 Ω` → Anode LED → `GND` | **Không bao giờ sáng** khi `unobservable` hoặc mất kết nối |
| LED Vàng *(Chú ý / Chưa quan sát được)* | `GPIO 26` → điện trở `220 Ω` → Anode LED → `GND` | Sáng tĩnh = `CAUTION`; nhấp nháy 1 Hz = `UNOBSERVABLE` |
| LED Đỏ *(Nguy hiểm)* | `GPIO 27` → điện trở `220 Ω` → Anode LED → `GND` | Sáng tĩnh kèm còi nhịp `250 ms` khi `DANGER` |
| Module còi chủ động 3,3V *(Active-LOW)* | `GPIO 33` → chân `IN/I/O`; `3V3` → `VCC`; `GND` → `GND` | Mặc định kích mức thấp (`OPEN_DRAIN + PULL_UP`), khớp `ChildSafe.pdf` |
| Nút nhấn vật lý **ACK (Đã xử lý)** | `GPIO 32` → chân `S/OUT`; `3V3` → `VCC` *(nếu dùng 3,3V)*; `GND` → `GND` | Tự học mức nghỉ lúc khởi động, chống dội `50 ms`, tắt còi ngay lập tức |
| Màn hình OLED 0,96" I2C SSD1306 | `GPIO 21` → `SDA`, `GPIO 22` → `SCL`, `3V3`, `GND` | Tự nhận địa chỉ `0x3C` (hoặc `0x3D`), bật sẵn trong cả MicroPython & `.ino` |

---

## 3. Nạp firmware lên ESP32 (MicroPython — khuyên dùng, hoặc Arduino IDE)

### Cách 1 — Nạp nhanh bằng MicroPython (không cần cài Arduino IDE, dùng sẵn cho bo đang chạy MicroPython)
Firmware MicroPython nằm tại [hardware/esp32_caregiver_hub_mpy/main.py](file:///c:/Users/admin/Documents/Python/childsafe/hardware/esp32_caregiver_hub_mpy/main.py). Nạp trực tiếp qua USB-Serial bằng [scripts/flash_esp32_mpy.py](file:///c:/Users/admin/Documents/Python/childsafe/scripts/flash_esp32_mpy.py):

```powershell
# Chế độ USB-Serial sẵn sàng ngay (tự nhận cổng CP210x, ví dụ COM7)
.venv\Scripts\python scripts\flash_esp32_mpy.py --port auto

# Chế độ kép Wi-Fi MQTT nội bộ + dự phòng USB-Serial (thay SSID/mật khẩu/IP LAN máy tính)
.venv\Scripts\python scripts\flash_esp32_mpy.py --port auto --wifi-ssid "TEN_WIFI" --wifi-pass "MAT_KHAU" --mqtt-host 192.168.50.249
```

### Cách 2 — Nạp bằng Arduino IDE (C++)
1. Cài gói bo mạch **esp32 by Espressif Systems** trong *Boards Manager* và chọn **ESP32 Dev Module**.
2. Vào *Library Manager*, cài thư viện **PubSubClient** (by Nick O'Leary), **Adafruit SSD1306** và **Adafruit GFX Library**.
3. Mở [esp32_caregiver_hub.ino](file:///c:/Users/admin/Documents/Python/childsafe/hardware/esp32_caregiver_hub/esp32_caregiver_hub.ino) và sửa `WIFI_SSID`, `WIFI_PASSWORD`, `MQTT_HOST` (IPv4 LAN của laptop).
4. Chọn đúng cổng COM (chip **CP2102**) và bấm **Upload**. Khi nạp xong, Serial Monitor (`115200 baud`) sẽ in `SELFTEST:OK` và `READY:CHILDSAFE_ESP32_HUB_V2`.

---

## 4. Chủ đề MQTT & giao thức thống nhất

Tiền tố mặc định: `childsafe/hub` (đổi bằng `--mqtt-topic`).

| Topic / Kênh | Hướng | Định dạng | Ý nghĩa |
|---|---|---|---|
| `childsafe/hub/cmd` | Laptop → ESP32 | JSON `{"state":"D","level":2,"reason":"...","seq":12}` hoặc 1 ký tự `N/U/C/D/F/H/T` | Cập nhật trạng thái hoặc nhịp tim `H` mỗi 3 s |
| `childsafe/hub/ack` | ESP32 → Laptop | JSON `{"event":"ack","transport":"mqtt","state":"D","seq":1}` | Người chăm sóc bấm nút vật lý `GPIO 33` |
| `childsafe/hub/status` | ESP32 → Laptop | JSON retained `{"status":"online"\|"offline","device":"..."}` | Theo dõi trực tuyến bằng MQTT Last Will (LWT) |
| `childsafe/hub/telemetry` | ESP32 → Laptop | JSON `{"event":"pong"\|"watchdog_timeout","rssi":-55}` | Phản hồi nhịp tim & cảnh báo watchdog 10 s |
| USB-Serial `115200` | Hai chiều | Ký tự `N/U/C/D/F/H/T` / dòng `ACK`, `PONG`, `WATCHDOG_TIMEOUT` | Kênh dự phòng tức thời tương thích ngược Arduino Uno |

---

## 5. Cách chạy cùng ChildSafe

### Cách A — Chế độ kép (MQTT nội bộ tự khởi chạy + dự phòng USB-Serial) *(khuyên dùng khi demo ViSEF)*
```powershell
.venv\Scripts\python scripts\web_demo.py --mqtt-broker auto --arduino-port auto
```
*(Nếu Windows Firewall hỏi quyền cho Python trên mạng nội bộ Private/LAN, bấm **Allow access** để ESP32 kết nối được cổng `1883`.)*

### Cách B — Chỉ dùng MQTT nội bộ không dây (đặt hộp ở phòng khác)
```powershell
.venv\Scripts\python scripts\web_demo.py --mqtt-broker auto
```
Hoặc dùng **Eclipse Mosquitto** sẵn có trên laptop:
```powershell
.venv\Scripts\python scripts\web_demo.py --mqtt-broker 127.0.0.1 --mqtt-port 1883
```

### Cách C — Chạy trong phiên đo thực nghiệm mù (`live_eval_session.py`)
```powershell
.venv\Scripts\python scripts\live_eval_session.py --id dev_khoa_01 --split dev --subject S1 --condition room_a `
  --kind adult --consent-confirmed --cam1 0 --cam2 1 --calibration outputs/stereo/B1.json `
  --notify --mqtt-broker auto --arduino-port auto
```

- **Xác thực tùy chọn (không lưu mật khẩu vào file cấu hình):** đặt biến môi trường `CHILDSAFE_MQTT_PASSWORD` và truyền `--mqtt-username childsafe` (hoặc đặt `phone_alerts.mqtt_username` trong `configs/default.yaml`).
- **Ghi nhật ký kiểm chứng:** Mọi cảnh báo phần cứng và độ trễ bấm nút `ACK` (`ack_after_s`) được ghi vào `hardware_delivery.csv` (tự khử trùng lặp khi ESP32 gửi `ACK` đồng thời qua cả MQTT và USB-Serial).
