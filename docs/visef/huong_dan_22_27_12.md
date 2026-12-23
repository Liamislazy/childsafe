# Cách chạy các phép thử 22–27/12

Công cụ do AI viết theo kế hoạch của nhóm. Mọi thứ mới chạy với camera giả. Nhóm tự đo, tự chọn ngưỡng và tự kết luận. Chạy lệnh từ thư mục gốc của dự án. Không file kết quả nào bị ghi đè: muốn làm lại thì đổi tên file cũ.

## Trước khi đo: chốt mức đạt

```powershell
.venv\Scripts\python scripts\score_two_cameras.py plan --out outputs/25 --seed 25
```

Lệnh tạo ba file:

- `outputs/nguong.json`: mức đạt của 7 tiêu chí, đang để trống. **Khoa và Lâm điền trước khi đo**, kèm ngày và tên người xác nhận. Nếu sửa sau khi có số đo, phiếu sẽ in cảnh báo.
- `outputs/25/nhan_kin.csv`: thứ tự gần–xa đã xáo. Chỉ người đặt vật (Khoa) được mở. Đo bằng thước rồi điền `distance_mm`.
- `outputs/25/nhan_loi.csv`: bốn lượt thử lỗi.

## 22/12: rà phần mềm bằng dữ liệu giả

Đã tái hiện và vá hai ca lỗi mô phỏng tại `82a5982` (hai vật cùng nhãn ở hai độ sâu khác nhau và mất 40% đầu vật bị vùng mặt che ở ảnh B / chạm mép ảnh); xem [ban_nhap_sua_loi_stereo.md](ban_nhap_sua_loi_stereo.md). Kiểm tra lại bằng:

```powershell
.venv\Scripts\python -m pytest tests/test_two_camera_trials.py tests/test_stereo.py tests/test_pairing.py -q
```

Các kết quả ngày 22/12 đều là dữ liệu giả lập, không ghi vào báo cáo như số đo camera thật.

## 23/12: xác nhận nguồn A/B, đo tải, đồng bộ và hiệu chuẩn

1. Che từng ống kính để xác nhận mã camera A/B (`--cam-a`, `--cam-b`), ghi cổng USB và độ phân giải thực.
2. Mở `docs/visef/den_dong_bo.html` trên điện thoại, tăng sáng tối đa, để cả hai camera cùng thấy.
3. Chạy đo tải và đồng bộ (đầu mô hình, 3 lượt × 60 giây mỗi chế độ, khoảng 10 phút). Lưu ý: mặc định `--ckpt` là `MOBILENET_CHECKPOINT`; trên máy không có tệp đó, truyền đường dẫn checkpoint local có sẵn (ví dụ `outputs/with_other/runs/efficientnet_b0_group_robust/best.pt`, khớp với `scripts/check_demo_readiness.py`):

```powershell
.venv\Scripts\python scripts\measure_two_cameras.py --cam-a 0 --cam-b 1 --kind doll --out outputs/23
```

   Nếu cần truyền checkpoint local: thêm `--ckpt outputs/with_other/runs/efficientnet_b0_group_robust/best.pt`.

4. Xem `outputs/23/tai.csv`. Nếu `mouth_frames` hoặc `object_frames` bằng 0 thì mô hình chưa chạy đủ các bước, số tải chỉ là sơ bộ.
5. Ghi lại `offset_ms` trong `outputs/23/dong_bo.csv` để dùng ở các bước sau. Nếu ô này trống thì chưa đo được đồng bộ.
6. In `docs/visef/ban_co_a4.pdf` ở **100%**, dán lên bìa cứng phẳng, đo cạnh một ô bằng thước.
7. Hiệu chuẩn từng bố trí (thay 25.0 bằng số vừa đo):

```powershell
.venv\Scripts\python scripts\calibrate_stereo.py --square-mm 25.0 --out outputs/stereo/B1.json
```

8. Kiểm tra bằng thước ở vị trí mới. Đặt bàn cờ tại vạch 0, bấm SPACE, dời đúng 100 mm rồi 200 mm:

```powershell
.venv\Scripts\python scripts\check_stereo.py --calibration outputs/stereo/B1.json --layout B1 --moves-mm 0 100 200 --out outputs/23
```

Làm lại với `B2`. Kết quả nối vào `outputs/23/sai_so.csv`.

## 24–25/12: gần–xa trên giá

Thêm `--ckpt <đường_dẫn_checkpoint_local>` nếu máy không có `MOBILENET_CHECKPOINT`.

Thử tự do trước, để chỉnh trên dev:

```powershell
.venv\Scripts\python scripts\stereo_probe.py --calibration outputs/stereo/B1.json --offset-ms 0
```

Bấm H để che miệng ở B bằng phần mềm. Log ghi `hidden_b`, nên không lẫn với mất dấu tự nhiên.

Đo 24 lượt (Khoa đặt vật theo `nhan_kin.csv`, Lâm bấm SPACE và không xem nhãn; R để làm lại lượt vừa rồi):

```powershell
.venv\Scripts\python scripts\stereo_probe.py --calibration outputs/stereo/B1.json --offset-ms 0 --trials 24 --log outputs/25/log_cap.csv
```

Bốn lượt lỗi, theo thứ tự trong `nhan_loi.csv`: che đầu vật bằng tay; che kín ống kính hoặc rút camera B; ghép trễ; mốc 3D cũ (bấm H, đợi hơn 1 giây rồi mới SPACE).

```powershell
.venv\Scripts\python scripts\stereo_probe.py --calibration outputs/stereo/B1.json --offset-ms 0 --trials 4 --log outputs/25/log_loi.csv
```

Lượt "ghép trễ" cần một lần chạy riêng với `--offset-ms` lệch thêm 200, vì lệch này không tạo được giữa chừng. Đổi cột `trial` của lần chạy đó cho khớp `nhan_loi.csv` rồi gộp vào `log_loi.csv`, ghi rõ trong nhật ký.

Chấm:

```powershell
.venv\Scripts\python scripts\score_two_cameras.py pairs --out outputs/25
```

```powershell
.venv\Scripts\python scripts\score_two_cameras.py faults --out outputs/25
```

## 26/12: cùng sự kiện

```powershell
.venv\Scripts\python scripts\stereo_probe.py --calibration outputs/stereo/B1.json --offset-ms 0 --log outputs/26/log_su_kien.csv
```

Người gán nhãn không nhìn màn hình. Cột `clock` trong log là giờ máy tính, dùng để đổi giờ ghi tay sang giây (`t`). Ghi `outputs/26/nhan.csv` với các cột `start,end,label` tính bằng giây theo `t`. Nhãn `unsafe_mouthing` là ca nguy hiểm, nhãn khác (`eating`, `drinking`, `face_touch`...) là âm tính. Đoạn không có nhãn không bị tính là báo nhầm. Mỗi lần chạy `t` bắt đầu lại từ 0, nên chấm từng phiên trong thư mục riêng.

```powershell
.venv\Scripts\python scripts\score_two_cameras.py events --out outputs/26
```

## 27/12: phiếu đạt hoặc không đạt

```powershell
.venv\Scripts\python scripts\score_two_cameras.py sheet --root outputs --variant anchor --layout B1
```

`outputs/27/phieu.md` so số đo với mức đã chốt. Thiếu số thì ghi "Chưa đo", thiếu mức thì ghi "Chưa chốt mức", không bao giờ tự cho đạt. Khoa và Lâm chọn phương án và viết `27/quyet_dinh.md`.
