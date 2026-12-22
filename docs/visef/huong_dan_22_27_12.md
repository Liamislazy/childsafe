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

## 22/12: tải và đồng bộ

1. Mở `docs/visef/den_dong_bo.html` trên điện thoại, tăng sáng tối đa, để cả hai camera cùng thấy.
2. Chạy (đầu mô hình, 3 lượt × 60 giây mỗi chế độ, khoảng 10 phút):

```powershell
.venv\Scripts\python scripts\measure_two_cameras.py --cam-a 0 --cam-b 1 --kind doll --out outputs/22
```

3. Xem `tai.csv`. Nếu `mouth_frames` hoặc `object_frames` bằng 0 thì mô hình chưa chạy đủ các bước, số tải chỉ là sơ bộ.
4. Ghi lại `offset_ms` trong `dong_bo.csv` để dùng ở các bước sau. Nếu ô này trống thì chưa đo được đồng bộ.

## 23/12: hiệu chuẩn

1. In `docs/visef/ban_co_a4.pdf` ở **100%**, dán lên bìa cứng phẳng, đo cạnh một ô bằng thước.
2. Hiệu chuẩn từng bố trí (thay 25.0 bằng số vừa đo):

```powershell
.venv\Scripts\python scripts\calibrate_stereo.py --square-mm 25.0 --out outputs/stereo/B1.json
```

3. Kiểm tra bằng thước ở vị trí mới. Đặt bàn cờ tại vạch 0, bấm SPACE, dời đúng 100 mm rồi 200 mm:

```powershell
.venv\Scripts\python scripts\check_stereo.py --calibration outputs/stereo/B1.json --layout B1 --moves-mm 0 100 200 --out outputs/23
```

Làm lại với `B2`. Kết quả nối vào `outputs/23/sai_so.csv`.

## 24–25/12: gần–xa trên giá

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
