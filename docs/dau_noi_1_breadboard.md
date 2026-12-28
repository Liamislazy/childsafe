# Hướng dẫn thu gọn mạch ESP32 ChildSafe vào duy nhất 1 Breadboard (400 lỗ)

> **An toàn trước khi thao tác:** **Rút cáp USB-C khỏi bo ESP32** trước khi tháo hoặc cắm lại bất kỳ dây nào. Chỉ cấp nguồn **`3V3`** (tuyệt đối không cắm vào chân `VIN`/`5V`). Không cần hàn thiếc, không cần mua thêm dây — dùng lại 100% dây đực–cái và đực–đực hiện có từ `ChildSafe.pdf` (*Bản lắp thử 01*).

---

## Nguyên tắc thu gọn (tận dụng hết 1 bảng trắng 400 lỗ)

Bảng 400 lỗ có 3 vùng độc lập nhau về điện:
1. **Hai thanh nguồn chạy dọc mép (`+` Đỏ và `-` Xanh):** mỗi thanh nối thông suốt từ đầu đến cuối → dùng để chia chung **`3V3`** và **`GND`** cho toàn bộ mạch (3 LED, OLED, Còi, Nút đỏ).
2. **Nửa trên (`a–e`, cột 1–30):** giữ nguyên **3 điện trở 220 Ω + 3 đèn LED Xanh / Vàng / Đỏ** y hệt bản đang chạy.
3. **Nửa dưới (`f–j`, cột 1–30 — tách biệt hoàn toàn với `a–e` bởi rãnh giữa):** dùng làm 4 cầu nối tín hiệu cho OLED (`SDA`, `SCL`), Còi (`I/O`) và Nút đỏ (`OUT`) nếu bạn dùng dây đực–cái *(nếu có dây cái–cái thì cắm thẳng từ ESP32 sang module, bỏ qua cả 4 cầu này)*.

---

## Các bước làm lần lượt (khoảng 5 phút)

### Bước 1 — Bỏ hẳn Bảng B (bảng trắng bên phải)
* Rút các dây đang cắm trên Bảng B và cất Bảng B đi.
* **Giữ nguyên** 3 điện trở `220 Ω` (`R1, R2, R3`) và 3 đèn LED trên nửa `a–e` của Bảng A:
  * LED Xanh: `R1 (a5 ↔ a9)`, LED chân dài `+` ở `d9`, chân ngắn `−` ở `d10`.
  * LED Vàng: `R2 (a13 ↔ a17)`, LED chân dài `+` ở `d17`, chân ngắn `−` ở `d18`.
  * LED Đỏ: `R3 (a21 ↔ a25)`, LED chân dài `+` ở `d25`, chân ngắn `−` ở `d26`.

### Bước 2 — Cấp nguồn chung lên 2 thanh dọc `+` (Đỏ) và `-` (Xanh) của Bảng A
| STT | Đầu thứ nhất | Đầu thứ hai (trên Bảng A) | Chức năng |
|---|---|---|---|
| 1 | `ESP32 3V3` | **Thanh Đỏ (`+`)** | Nguồn `3,3 V` chung toàn mạch |
| 2 | `ESP32 GND` | **Thanh Xanh (`-`)** | Mass `GND` chung toàn mạch |
| 3 | `e10` *(mass LED Xanh)* | **Thanh Xanh (`-`)** | Nối mass LED Xanh *(dây đực–đực)* |
| 4 | `e18` *(mass LED Vàng)* | **Thanh Xanh (`-`)** | Nối mass LED Vàng *(dây đực–đực)* |
| 5 | `e26` *(mass LED Đỏ)* | **Thanh Xanh (`-`)** | Nối mass LED Đỏ *(dây đực–đực)* |

*(Mẹo: nếu các dây mass LED cũ đã chụm về `e2/d2/c2`, bạn chỉ cần giữ nguyên 3 dây đó và cắm thêm **1 dây đực–đực duy nhất** từ `a2` sang **Thanh Xanh (`-`)** là xong!)*

### Bước 3 — Nối 3 dây điều khiển LED (giữ nguyên như cũ)
| STT | Chân trên ESP32 | Lỗ trên Bảng A | Chức năng |
|---|---|---|---|
| 6 | `GPIO 25` (`D25`) | `e5` | Điều khiển LED **Xanh lá** |
| 7 | `GPIO 26` (`D26`) | `e13` | Điều khiển LED **Vàng** |
| 8 | `GPIO 27` (`D27`) | `e21` | Điều khiển LED **Đỏ** |

### Bước 4 — Cấp nguồn `3V3` và `GND` cho 3 module từ thanh dọc Bảng A
| STT | Chân trên module | Thanh nguồn trên Bảng A | Lưu ý |
|---|---|---|---|
| 9 | `OLED VCC` | **Thanh Đỏ (`+`)** | Nhìn chữ in trên bo OLED, không đoán thứ tự |
| 10 | `OLED GND` | **Thanh Xanh (`-`)** | |
| 11 | `Còi VCC / +` | **Thanh Đỏ (`+`)** | Còi xanh Active-LOW chạy ở `3,3 V` |
| 12 | `Còi GND / −` | **Thanh Xanh (`-`)** | |
| 13 | `Nút đỏ VCC` | **Thanh Đỏ (`+`)** | |
| 14 | `Nút đỏ GND` | **Thanh Xanh (`-`)** | |

### Bước 5 — Nối 4 dây tín hiệu (qua nửa dưới `f–j` của Bảng A bằng dây đực–cái)
| STT | Chân trên ESP32 | Lỗ cầu nối (nửa `f–j`) | Chân trên module | Chức năng |
|---|---|---|---|---|
| 15–16 | `GPIO 21` (`D21`) → `f5` | Cột `5` (`f5 ↔ j5`) | `j5` → `OLED SDA` | Dữ liệu I²C OLED |
| 17–18 | `GPIO 22` (`D22`) → `f8` | Cột `8` (`f8 ↔ j8`) | `j8` → `OLED SCL` | Xung I²C OLED |
| 19–20 | `GPIO 33` (`D33`) → `f15` | Cột `15` (`f15 ↔ j15`) | `j15` → `Còi I/O / S` | Còi Active-LOW (`LOW` kêu, `HIGH` tắt) |
| 21–22 | `GPIO 32` (`D32`) → `f22` | Cột `22` (`f22 ↔ j22`) | `j22` → `Nút đỏ OUT` | Nút nhấn vật lý **ACK** |

*(Nếu sau này có dây **cái–cái**, bạn cắm trực tiếp 4 cặp `D21→SDA`, `D22→SCL`, `D33→Còi I/O`, `D32→Nút OUT` là còn gọn hơn nữa — không cần dùng nửa `f–j` luôn!)*

---

## Kiểm tra sau khi đấu lại
1. Kiểm tra bằng mắt 2 lần xem dây **`3V3` (Đỏ)** và **`GND` (Xanh)** có cắm nhầm sang nhau không.
2. Cắm lại cáp USB-C vào PC (`COM7`): mạch sẽ tự chạy 3 đèn `Xanh → Vàng → Đỏ + 1 tiếng bíp`, OLED hiện `ChildSafe [USB]`, và `web_demo` tự nối lại mà **không cần nạp lại code**.
3. Khi lắp vào **vỏ hộp in 3D**, bạn chỉ cần rút 3 bóng LED khỏi lỗ breadboard rồi nối mỗi bóng bằng 2 dây cái–đực kéo lên 3 lỗ tròn `5,2 mm` ngay dưới màn hình OLED trên nắp hộp (điện trở `220 Ω` vẫn nằm gọn trên breadboard ở đáy hộp).
