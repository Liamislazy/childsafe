# Kết quả huấn luyện và đánh giá ngoại tuyến trên Google Colab Pro (25–26/12/2026)

> **Phạm vi dữ liệu (đọc kỹ trước khi trích vào báo cáo ViSEF):** Mọi chỉ số dưới đây đo trên **ảnh tĩnh ngoại tuyến** (`ChildSUn`, `Open Images`, `COCO val2017`) không chứa ảnh trẻ em (đã lọc bỏ ảnh có nhãn `Boy`/`Girl` và loại tác giả trùng giữa tập train và tập chấm). Các con số này **không** thay thế phép đo camera thật (recall sự kiện, báo nhầm/giờ, độ trễ 2 camera và điện thoại trên tập `dev`/`test` người lớn có phiếu đồng ý).

---

## 1. Cấu hình huấn luyện & kiểm soát tài nguyên

- **Môi trường:** Google Colab Pro — 1× NVIDIA Tesla T4 (15,36 GB VRAM, 2 vCPU, 12 GB RAM), PyTorch CUDA, hoàn tất và tắt VM lúc **01:58 ngày 26/12/2026** (`Active assignments: 0`, tổng tiêu hao **2,50 compute units**).
- **Mã nguồn khóa tại commit:** `9142f1f` (`main`).
- **Bộ dữ liệu ảnh đời thường (`scripts/build_everyday_set.py`):** 36.941 ảnh tải thành công (0 lỗi): `train = 32.298`, `dev = 1.493`, `test = 1.544`, `coco = 1.606` + bộ `ChildSUn` (chia nhóm theo ảnh nguồn + pHash/dHash).
- **Quy trình tách biệt `dev` và `test`:** Toàn bộ nhiệt độ hiệu chuẩn (`temperature`), trọng số ý kiến thứ hai (`second_opinion`), trọng số nhánh tên vật (`names.pt`) và ngưỡng **PAC Conformal** đều được khớp **duy nhất trên `dev` / `ChildSUn val`**. Tập `test`, `COCO val2017` và `ChildSUn test` chỉ được chấm **một lần duy nhất** ở bước cuối (`--final`).

### Bảng trọng số đã tải về máy cục bộ và mã băm SHA-256 (đã kiểm tra nạp cục bộ thành công ngày 26/12/2026)

| Tệp cục bộ (`outputs/` & `models/`) | Vai trò | Dung lượng | SHA-256 |
|---|---|---:|---|
| `outputs/everyday/live_gpu/best.pt` | **ConvNeXt-Small** (`convnext_small.fb_in22k_ft_in1k`, 8 epoch × 30.000, `T = 0,926`) | 197.967.733 B | `25416655b74e43827f209da8d7f29def16a519ee1926cfddd3d35404dec9c0c1` |
| `outputs/everyday/live_gpu/names.pt` | Nhánh 693 tên vật (506 tên có ảnh, khớp hash `live_gpu/best.pt`, 6 epoch) | 46.469.653 B | `2186dcfa9e214af72cf4dad56963c9f08bdbba964bdb9733234672502daa3a92` |
| `outputs/everyday/live_gpu/conformal_gate.json` | Cổng PAC Conformal cấp vật ($\alpha=0,05, \delta=0,05$, `safe_pass_max = 0,086673`) | 175 B | `7d3352a15c643bd79305e0469426f7e71e1d7e0d77cc1eae890509eb4401c422` |
| `outputs/everyday/live/best.pt` | **MobileNetV3-Large chưng cất** từ ConvNeXt-Small (`teacher_weight = 0,7`, 8 epoch × 24.000, `T = 0,900`) | 17.068.885 B | `e2b68b7185f30eec725f9fcc25b10c77d184834d35da74f4f662d78a1f7729f6` |
| `outputs/everyday/live/names.pt` | Nhánh 693 tên vật chưng cất từ `live_gpu/names.pt` (5 epoch) | 9.438.760 B | `da10cc023ba7244fe2d782ff56bbf8ccb243a402ecd8764cf7a8d199f5564ff3` |
| `outputs/everyday/live/conformal_gate.json` | Cổng PAC Conformal cấp vật ($\alpha=0,05, \delta=0,05$, `safe_pass_max = 0,065321`) | 175 B | `d303be7e7de1c267a50f00a88cdfb5e6b5f16a37ecfef45fa97ee8578011793e` |
| `models/yolo11m-seg.pt` | Bộ dò phân đoạn GPU chính | 45.400.152 B | `eb9a06f63e2206c35d68d839b08c362429ebecf933ad54c1ad68b2fd001c17cf` |
| `models/yolo11s-seg.pt` | Bộ dò phân đoạn GPU dự phòng tốc độ | 20.669.228 B | `1caa81c0195412efa411b632bcfb8c184939dddb6ae41f6a80c41b211ff257c3` |

---

## 2. Kết quả chấm cuối một lần trên các tập ẩn (`outputs/everyday/final.json`)

### 2.1. Phân loại vật trên crop (`ChildSUn test`, `Open Images test`, `COCO val2017`)

| Tập kiểm tra | Mô hình & luật | Nhận đúng tên | Vật nguy hiểm / sắc gọi là nguy hiểm | Vật sắc gọi là vô hại | Vật vô hại gọi nhầm là nguy hiểm |
|---|---|---:|---:|---:|---:|
| **ChildSUn test** ($n=789$) | ConvNeXt-Small (`live_gpu`) | **94,93%** [91,6–97,7] | **96,58%** [93,2–99,2] | — | **2,44%** [0,0–5,8] |
| **ChildSUn test** ($n=789$) | MobileNetV3-Large chưng cất (`live`) | 91,38% [87,2–95,3] | 95,00% [90,5–98,7] | — | 4,89% [1,4–9,1] |
| **Open Images test** ($n_{\text{sharp}}=385$) | ConvNeXt-Small (best name) | **92,96%** [90,6–95,1] | 93,77% [90,8–96,5] | **1,04%** | **1,78%** |
| **Open Images test** ($n_{\text{sharp}}=385$) | **ConvNeXt-Small (group rule)** | **92,96%** [90,6–95,1] | **96,88%** [94,7–98,6] | **1,04%** | 2,05% |
| **Open Images test** ($n_{\text{sharp}}=385$) | MobileNetV3 chưng cất (best name) | 81,34% [77,9–84,9] | 74,03% [68,5–79,1] | 3,12% | 2,21% |
| **Open Images test** ($n_{\text{sharp}}=385$) | **MobileNetV3 chưng cất (group rule)** | 81,34% [77,9–84,9] | **89,35%** [85,2–92,8] | 3,12% | 3,34% |
| **COCO val2017** ($n_{\text{sharp}}=353$, ngoại miền) | **ConvNeXt-Small (group rule)** | **80,44%** [76,8–84,1] | **86,69%** [83,2–90,1] | 3,40% | **2,51%** |
| **COCO val2017** ($n_{\text{sharp}}=353$, ngoại miền) | MobileNetV3 chưng cất (group rule) | 72,18% [68,2–76,0] | 76,49% [72,5–80,7] | **2,83%** | 4,49% |

Chi tiết từng lớp nguy hiểm trên **Open Images test** (luật nhóm):
- **ConvNeXt-Small:** dao `99,2%`, kéo `100,0%`, nĩa `92,7%`, bút `99,1%`, đồng xu `100,0%`, ổ cắm `100,0%` ($n=3$), máy sưởi `33,3%` ($n=3$).
- **MobileNetV3-Large chưng cất:** dao `90,9%`, kéo `100,0%`, nĩa `86,1%`, bút `97,4%`, đồng xu `100,0%`, ổ cắm `100,0%` ($n=3$), máy sưởi `0,0%` ($n=3$).

### 2.2. Phát hiện nguyên khung: YOLO + Ý kiến thứ hai (`second_opinion`) so với ứng dụng trước 23/12

| Cấu hình nguyên khung | `Open Images test` — vật sắc tìm thấy ($n=385$) | `Open Images test` — bút tìm thấy ($n=116$) | `COCO val2017` — vật sắc tìm thấy ($n=353$) | `COCO val2017` — báo nhầm / 100 ảnh |
|---|---:|---:|---:|---:|
| `yolo11m-seg` đơn lẻ (từ 0,35) | 82,60% | 40,52% | 57,22% | 1,91 |
| `yolo11m-seg` hoặc ConvNeXt (luật cũ trước 23/12) | 87,01% | 53,45% | 58,92% | 7,23 |
| **`yolo11m-seg + ý kiến thứ hai ConvNeXt (possible)`** | **90,65%** [87,3–93,9] | **65,52%** [56,8–74,2] | **71,10%** [65,8–76,5] | **6,55** |
| **`yolo11m-seg + ý kiến thứ hai ConvNeXt (certain)`** | **89,35%** [85,8–92,8] | 62,07% [52,5–71,7] | 63,17% [57,9–68,4] | **3,68** |
| **`yolo11s-seg + ý kiến thứ hai ConvNeXt (possible)`** | **92,99%** [90,0–95,6] | **67,24%** [56,9–77,4] | 63,17% [57,7–68,5] | 5,87 |
| `yolo11s-seg + ý kiến thứ hai MobileNetV3 (possible)` | 89,87% [86,2–93,1] | 59,48% [48,8–69,8] | 63,17% [57,9–68,4] | 6,14 |
| `yolo11n-seg` đơn lẻ (từ 0,35) | 57,40% | 24,14% | 28,90% | 0,68 |
| `yolo11n-seg` hoặc MobileNetV3 (luật cũ trước 23/12) | 62,60% | 31,90% | 30,03% | 5,32 |
| **`yolo11n-seg + ý kiến thứ hai MobileNetV3 (possible)`** | **80,52%** [75,3–85,4] | **56,90%** [46,7–67,3] | **45,33%** [39,8–51,3] | **5,18** |
| `yolo11n-seg + ý kiến thứ hai MobileNetV3 (certain)` | 68,83% [61,4–75,9] | 50,00% [40,0–60,7] | 34,84% [29,4–40,6] | **0,82** |

*Ghi chú:* Trên `Open Images test`, `false_per_100_pictures` được để trống (`null`) vì bộ nhãn không gắn hết mọi vật nền; báo nhầm/100 ảnh được chấm trên `dev` và `COCO val2017` (gắn nhãn đầy đủ). Kết quả cho thấy cơ chế **ý kiến thứ hai** tăng đồng thời tỉ lệ bắt vật sắc (`+12,18` điểm % trên COCO với `yolo11m-seg + ConvNeXt` so với luật cũ) và **giảm** báo nhầm (`7,23 → 6,55` ở mức possible và `3,68` ở mức certain). Tuy nhiên với **bút trên COCO** (`n=26`, vật rất mảnh trong cảnh rối), YOLO nguyên khung vẫn chỉ tìm thấy `7,7–11,5%`, khẳng định lý do cần giữ bước phóng to ROI quanh tay–miệng trên runtime.

---

## 3. Hiệu chuẩn cổng PAC Conformal cấp vật (3.097 ảnh `dev + ChildSUn val`, 517 vật nguy hiểm)

Chứng minh thực nghiệm cho lỗ hổng của hiệu chuẩn cấp ảnh (khi một vật có nhiều ảnh tăng cường/crop lặp lại) so với hiệu chuẩn **cấp vật + cận PAC Clopper–Pearson** ($\alpha = 0,05, \delta = 0,05$):

| Mô hình | Phương pháp cổng | Ngưỡng `safe_pass_max` | Bỏ sót cấp ảnh | **Bỏ sót cấp vật** (mục tiêu $\le 5\%$) | Tỉ lệ cho qua vật an toàn | Tỉ lệ trì hoãn (`uncertain`) |
|---|---|---:|---:|---:|---:|---:|
| **ConvNeXt-Small (`live_gpu`)** | Ngưỡng cố định `0,30` | `0,30000` | 5,29% | **6,77%** *(vượt 5%)* | 94,34% | 2,45% |
| | Conformal cấp ảnh ($\alpha=0,05$) | `0,20610` | 4,96% | **6,19%** *(vẫn vượt 5%)* | 93,06% | 3,45% |
| | Conformal tách theo vật ($\alpha=0,05$) | `0,12819` | 4,08% | 4,84% | 91,42% | 4,88% |
| | **PAC Conformal cấp vật ($\alpha=0,05, \delta=0,05$)** | **`0,08667`** | **2,98%** | **3,29%** | 89,68% | 6,43% |
| **MobileNetV3 chưng cất (`live`)** | Ngưỡng cố định `0,30` | `0,30000` | 6,62% | **8,70%** *(vượt 5%)* | 88,22% | 5,55% |
| | Conformal cấp ảnh ($\alpha=0,05$) | `0,17800` | 4,85% | **6,58%** *(vẫn vượt 5%)* | 84,34% | 8,81% |
| | Conformal tách theo vật ($\alpha=0,05$) | `0,11860` | 3,64% | 4,84% | 81,83% | 10,95% |
| | **PAC Conformal cấp vật ($\alpha=0,05, \delta=0,05$)** | **`0,06532`** | **2,54%** | **3,48%** | 75,84% | 15,50% |

---

## 4. Nhánh 693 tên vật chi tiết (`names.pt`, đánh giá 5-fold CV trên `dev`: 2.192 vật, 245 tên, 1.414 ảnh)

| Cấu hình | YOLO đơn lẻ (đúng / gần đúng) | Nhánh mạng đơn lẻ (đúng / gần đúng) | Hợp nhất `both` (đúng / gần đúng) | Khi hiển thị $\ge 0,7$ (phủ / đúng / gần đúng) | Vật nguy hiểm bị gọi nhầm thành thức ăn |
|---|---|---|---|---|---:|
| **`live_gpu` + `yolo11m-seg`** (`w=[0,952, 0,724]`) | 41,3% / 47,4% | 56,4% / 67,7% | **62,6% / 71,8%** | 53% / **84%** / **92%** | **6 / 463 (1,3%)** |
| `live_gpu` + `yolo11s-seg` (`w=[0,962, 0,720]`) | 37,5% / 43,4% | 56,4% / 67,7% | 62,0% / 71,4% | 51% / 83% / 91% | 6 / 463 (1,3%) |
| `live` + `yolo11s-seg` (`w=[1,016, 0,887]`) | 37,5% / 43,4% | 42,9% / 54,2% | 51,7% / 60,9% | 37% / 79% / 88% | **2 / 463 (0,4%)** |
| `live` + `yolo11n-seg` (`w=[1,030, 0,860]`) | 30,5% / 35,9% | 42,9% / 54,2% | 48,9% / 58,7% | 33% / 78% / 87% | 4 / 463 (0,9%) |

---

## 5. Phần chưa chạy trong phiên Colab 25–26/12 (ghi rõ để không hiểu nhầm)

1. **Tắt Colab đúng 01:58 sáng trước giờ ngắt mạng 02:00:** Vì vậy `conformal_final.json` (chấm PAC Conformal trên tập ẩn `test`/`coco`/`ChildSUn test`) và `evaluate_names.py --part test/coco` chưa kịp xuất trên Colab. Toàn bộ trọng số (`live_gpu/`, `live/`) và `conformal_gate.json` đã ở trên máy cục bộ và có thể chạy bổ sung khi cần hoặc ưu tiên đo trực tiếp trên camera thật.
2. **Chưa thay thế đo thực tế:** Nhóm vẫn bắt buộc hoàn tất thu tập `dev` và `test` độc lập bằng 2 camera + điện thoại thật (và hộp cảnh báo phần cứng) trước mốc khóa cấu hình **03/01/2027** và dừng nghiên cứu **09/01/2027**.
