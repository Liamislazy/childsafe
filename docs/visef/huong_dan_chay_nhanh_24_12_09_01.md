# Hướng dẫn chạy nhanh từng bước (24/12/2026 → 15/01/2027)

*Tài liệu lệnh thực hành PowerShell copy-paste cho Khoa và Lâm. **Lưu ý quy chế mới (24/12):** ViSEF không cho phép tiếp tục nghiên cứu/cải tiến sau hạn nộp 15/01/2027 — vì vậy toàn bộ nâng cấp phần mềm, mô hình Colab Pro và đo kiểm `dev` phải hoàn tất và khóa chậm nhất **03/01/2027**, chấm độc lập xong **08/01**, kết thúc nghiên cứu **09/01/2027**.*

---

## 0. Kiểm tra trước khi bắt đầu (chạy tại thư mục `childsafe`)

```powershell
git pull origin main
.venv\Scripts\python scripts\check_demo_readiness.py
```

**Lưu ý về file model trên máy này (kiểm tra ngày 24/12):**
- Đã có sẵn: `models/yolo11n-seg.pt`, `models/face_landmarker.task`, `models/hand_landmarker.task`, và `outputs/with_other/runs/efficientnet_b0_group_robust/best.pt`.
- Nếu máy chưa có `outputs/everyday/live_gpu/best.pt` hoặc `outputs/everyday/live/best.pt` (bản ConvNeXt-S / MobileNetV3-L học từ ảnh đời thường của Lâm) → **chép từ Google Drive/máy Lâm hoặc huấn luyện lại bằng Google Colab Pro ở Mục 2** rồi đặt đúng đường dẫn trên. Trong lúc chờ, luôn truyền tường minh `--ckpt outputs/with_other/runs/efficientnet_b0_group_robust/best.pt` và **hai bạn phải dùng cùng 1 file checkpoint** trong cùng đợt đo.

---

## 1. Trước khi mở camera — Chốt ngưỡng và xáo lịch mù (10 phút)

```powershell
.venv\Scripts\python scripts\score_two_cameras.py plan --out outputs/25 --seed 25
```

1. **Khoa + Lâm cùng mở `outputs/nguong.json` và tự điền 7 mức đạt + ngày + tên xác nhận TRƯỚC khi chạy phép đo đầu tiên.** (Không sửa sau khi đo.)
2. Chỉ **Khoa** mở `outputs/25/nhan_kin.csv` (Lâm không xem trước ngày 25/12).

---

## 2. Chạy song song trên Google Colab Pro (tăng độ chính xác nhận dạng đồ vật)

1. Tải file [`notebooks/childsafe_colab_pro_upgrade.ipynb`](../../notebooks/childsafe_colab_pro_upgrade.ipynb) lên Google Colab (chọn Runtime **T4 / L4 / A100 GPU**, kết nối Google Drive).
2. Chạy tuần tự 8 cell trong notebook để:
   - Huấn luyện bộ phân loại đời thường nâng cao (`convnext_small` hoặc `convnext_base`, 12 epochs) + khớp trọng số "ý kiến thứ hai" trên tập `dev` (`evaluate_everyday.py --fit`) + chấm đúng 1 lần trên `test`.
   - Thu bổ sung các tên đồ vật Việt Nam/gia đình còn thiếu trong `configs/ten_vat.txt` từ V3Det (`scripts/collect_v3det_names.py`) và huấn luyện nhánh `names.pt`.
3. Tải checkpoint đạt tốt hơn trên `dev` về đặt tại:
   - `outputs/everyday/live_gpu/best.pt` (máy có GPU NVIDIA) hoặc `outputs/everyday/live/best.pt`
   - `outputs/everyday/live_gpu/names.pt` (nếu nhánh 693 tên vượt mốc đối chứng trên `dev`)

---

## 3. Đợt đo 2 camera 24–27/12 (chốt phương án ngày 27/12)

### Bước 3.1 — Đo tải & đồng bộ 2 camera (dùng đầu mô hình + mở `docs/visef/den_dong_bo.html` trên điện thoại)
```powershell
.venv\Scripts\python scripts\measure_two_cameras.py --cam-a 0 --cam-b 1 --kind doll --out outputs/23 `
    --ckpt outputs/with_other/runs/efficientnet_b0_group_robust/best.pt
```
Kiểm tra `outputs/23/tai.csv` (`mouth_frames > 0`, `object_frames > 0`, `b_processed_pair_pct`, `raw_p90_abs_gap_ms`, `rejected_pct`) và lấy `offset_ms` trong `outputs/23/dong_bo.csv`.

### Bước 3.2 — Hiệu chuẩn bàn cờ (`docs/visef/ban_co_a4.pdf`, in 100%) & kiểm bằng thước
```powershell
# Bố trí B1 (đo thực cạnh 1 ô vuông bằng thước, ví dụ 24.0 mm)
.venv\Scripts\python scripts\calibrate_stereo.py --cam1 0 --cam2 1 --square-mm 24.0 --out outputs/stereo/B1.json
.venv\Scripts\python scripts\check_stereo.py --cam1 0 --cam2 1 --calibration outputs/stereo/B1.json --layout B1 --moves-mm 0 100 200 --out outputs/23
```
*(Lặp lại cho bố trí `B2.json` nếu có hai vị trí đặt camera B khác nhau; chọn bố trí đạt sai số thước nhỏ hơn và thấy đủ đầu vật hơn.)*

### Bước 3.3 — Đo cặp gần–xa mù (25/12) & đo sự kiện thực (26/12)
```powershell
# Chạy probe cho từng lượt đo mù (25/12) — dùng --offset-ms lấy từ bước 3.1
.venv\Scripts\python scripts\stereo_probe.py --cam-a 0 --cam-b 1 --calibration outputs/stereo/B1.json `
    --offset-ms 0 --out outputs/25/run_01 --ckpt outputs/with_other/runs/efficientnet_b0_group_robust/best.pt

# Chấm bảng quyết định 27/12 (chấm tăng thêm anchor - both cho tiêu chí B mất miệng)
.venv\Scripts\python scripts\score_two_cameras.py sheet --root outputs --out outputs/27/phieu.md
```
**Ngày 27/12:** Dựa trên `outputs/27/phieu.md`, ghi `outputs/27/quyet_dinh.md` chốt **1 cấu hình duy nhất** (2 camera `both` / `anchor` / `failover`, hoặc 1 camera nếu 2 luồng trượt tải/đồng bộ/kiểm thước).

---

## 4. Kiểm thử đời thực 2 camera → laptop → điện thoại thật (28/12 → 08/01)

### Bước 4.1 — Thu ảnh đồ vật gia đình thật & đo độ tụt miền (domain shift)
1. Chụp ~150–300 ảnh đồ vật thật trong nhà (bút, đũa, kéo nhựa, nĩa, thìa, cốc, bát, đồ ăn Việt Nam, bóng nhỏ, đồng xu, pin trên bàn — **không chụp mặt trẻ em**) vào một thư mục ảnh.
2. Gán nhãn nhanh bằng công cụ có sẵn (`scripts/label_tool.py`) tạo `own_manifest.csv`, rồi chạy:
```powershell
.venv\Scripts\python scripts\evaluate_real_objects.py --manifest data/real_home/own_manifest.csv `
    --ckpt outputs/everyday/live_gpu/best.pt --out outputs/real_objects_dev
```
Xem `outputs/real_objects_dev/report.md` để biết lớp nào hoặc kích cỡ vật (`<=60px`) đang tụt chính xác nhiều nhất ngoài đời thực.

### Bước 4.2 — Chạy các phiên thực nghiệm mù trực tiếp (không lưu video, có thể nối điện thoại thật)
*Yêu cầu bắt buộc với người lớn: đã ký `docs/visef/phieu_dong_y_nguoi_lon.md` trước khi chạy và chỉ truyền mã ẩn danh (`S1`, `S2`...). Mỗi chủ thể chỉ thuộc đúng 1 tập (`dev` hoặc `test`).*

```powershell
# Cấu hình lưu địa chỉ điện thoại thật 1 lần (nếu chưa lưu)
$env:CHILDSAFE_NOTIFY_TOKEN = "<ALERT_TOKEN_CUA_BAN>"
.venv\Scripts\python scripts\web_demo.py --notify-url "https://<render-url>" --remember-phone

# Phiên đo mù đời thực (2 camera -> laptop -> điện thoại thật)
# Phím gán nhãn mù: 1=unsafe_mouthing  2=eating_drinking  3=overlap_far  4=ordinary  5=turned_away  0/SPACE=dừng  Q=kết thúc
.venv\Scripts\python scripts\live_eval_session.py `
    --id dev_s1_dim_01 --split dev --subject S1 --condition dim_table `
    --kind adult --consent-confirmed `
    --cam1 0 --cam2 1 --calibration outputs/stereo/B1.json `
    --notify
```
*(Muốn so A/B trên `dev` trước ngày khóa 03/01 với các đột phá phần mềm vừa nối vào runtime, thêm các cờ tùy chọn `--head-recovery`, `--upper-body-roi`, `--cusum` và/hoặc `--conformal-gate outputs/everyday/live_gpu/conformal_gate.json`.)*

### Bước 4.3 — Gộp & kiểm toán toàn tập `dev` (trước 03/01) và `test` (07–08/01, chấm đúng 1 lần)
```powershell
# Gộp tập dev để tinh chỉnh và chốt cấu hình trước 03/01
.venv\Scripts\python scripts\pool_live_eval.py --root outputs/live_eval --split dev

# Sau 03/01: KHÓA MÃ & CẤU HÌNH (không sửa code/ngưỡng nữa). Thu 04-06/01 với >=5 người lớn KHÁC dev.
# Chấm đúng 1 lần ngày 07-08/01:
.venv\Scripts\python scripts\pool_live_eval.py --root outputs/live_eval --split test
```
Công cụ `pool_live_eval.py` tự động kiểm toán 4 điều kiện (không trùng người giữa `dev`/`test`, có xác nhận đồng ý, có gán nhãn mù, mã/cấu hình/model đồng nhất qua SHA256) và xuất bảng gộp Recall, FA/giờ, cận trên Poisson 95%, độ phủ 1 cam vs 2 cam, stereo và p50/p90 giao nhận điện thoại `delivery.csv`.

---

## 5. Chạy bản Web Demo trình diễn (cho buổi thử phụ huynh & thi trực tiếp)

```powershell
# Chế độ chuẩn (mặc định giữ nguyên hành vi hiện có)
.venv\Scripts\python scripts\web_demo.py --no-age-filter

# Chế độ bật thử đầy đủ đột phá (chỉ giữ trên bản chốt nếu thắng đối chứng trên dev trước 03/01)
.venv\Scripts\python scripts\web_demo.py --no-age-filter `
    --two-cam-policy stereo_failover --head-recovery --upper-body-roi --cusum `
    --conformal-gate outputs/everyday/live_gpu/conformal_gate.json
```

---

## 6. Mốc hành chính bắt buộc cho hồ sơ nộp Bộ (`v1.0-submit`)

- **03/01/2027:** Khóa commit + hash cấu hình + checkpoint; ghi vào nhật ký.
- **04–06/01/2027:** Thu tập `test` độc lập ($\ge 5$ người lớn khác `dev`, $\ge 60$ phút âm tính đời thường/ăn uống/chồng hình giả).
- **07–08/01/2027:** Chạy `pool_live_eval.py --split test` **đúng 1 lần**, chốt số liệu báo cáo.
- **09/01/2027:** Dừng phần nghiên cứu đưa vào hồ sơ nộp Bộ; điền đầy đủ cột **"Nhóm đã làm"** trong `docs/visef/nhat_ky_ai.md` (không để trống ô nào).
- **12/01/2027 → ≤ 15/01/2027:** Bàn giao trường, kiểm tra lại toàn bộ hồ sơ và nộp Bộ. **Không chỉnh sửa mã, ngưỡng hay chạy nghiên cứu bổ sung sau khi đã nộp hồ sơ**; chỉ luyện trình bày poster và diễn tập demo trên đúng bản mã đã khóa.
