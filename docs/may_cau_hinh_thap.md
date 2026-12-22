# Chạy trên máy cấu hình thấp

Dành cho laptop không có card NVIDIA nhưng có GPU tích hợp trong chip Intel.

## Cài một lần

```powershell
uv pip install --python .venv openvino==2026.5.1
.venv\Scripts\python scripts\setup_intel_gpu.py
```

Lệnh thứ hai chuyển `models/yolo11n-seg.pt` sang dạng OpenVINO, không cần mạng, rồi in tốc độ trên máy đó. Đổi file `.pt` thì phải chạy lại; nếu quên, app dùng PyTorch như cũ. Sau đó app tự chọn: NVIDIA, rồi GPU Intel, rồi CPU.

## Kết quả đo ngày 22/12/2026

Máy đo: i5-13420H, Intel UHD Graphics, tắt card NVIDIA, chỉ cho dùng 4 nhân tiết kiệm điện. Đây là giả lập, **chưa đo trên máy yếu thật**. GPU tích hợp của máy yếu hơn có thể chậm hơn.

| 22 khung video 1280x720 | PyTorch trên CPU | GPU Intel |
|---|---|---|
| Cả hệ thống, trung vị (lần 1 / lần 2) | 397 / 412 ms | 214 / 224 ms |
| Cả hệ thống, phân vị 90 | 649 / 783 ms | 399 / 428 ms |
| Riêng bộ dò, trung bình | 282 / 321 ms | 63 / 63 ms |

Cảnh báo giống nhau ở cả 22 khung, nhưng không khung nào có vật ở gần miệng.

## Có bỏ sót vật không

240 ảnh Open Images (tập validation), 388 vật thuộc 7 loại, không dùng ảnh có nhãn trẻ em. Ngưỡng điểm 0,35, tính là tìm thấy khi đúng tên và IoU từ 0,5.

| Cách chạy | Tìm thấy | Vật nhỏ | Khung không khớp nhãn |
|---|---|---|---|
| PyTorch 640 | 175 (45,1%) | 11/28 | 86 |
| GPU Intel 640 | 175 (45,1%) | 12/28 | 94 |
| PyTorch 480 | 189 (48,7%) | 9/28 | 71 |
| PyTorch 320 | 184 (47,4%) | 6/28 | 57 |

- So với PyTorch, GPU Intel có 89,3% khung trùng gần khít (IoU từ 0,9); đường viền trùng 98,7% (trung vị).
- Ảnh 320 bỏ sót nhiều vật nhỏ hơn (6 so với 11), nên giữ 640. Chỉ có 28 vật nhỏ, chưa đủ để kết luận chắc.
- Nhãn Open Images có thể thiếu, nên cột cuối không phải số báo nhầm thật.

## Nhận đúng vật sắc nhọn (23/12/2026)

Máy không có card NVIDIA dùng YOLO11n và mạng MobileNetV3 đã học thêm ảnh đời thường. Trên ảnh để dành, dao, nĩa, kéo tìm thấy trong ảnh nguyên khung tăng từ 64,2% lên 80,2% (Open Images test) và từ 28,9% lên 45,9% (COCO). Số khung báo nhầm trên 100 ảnh giảm từ 13,9 xuống 5,3. Chi tiết: mục "Học thêm ảnh đời thường" trong `docs/visef/kien_truc.md`.

Máy có NVIDIA nhưng bị chậm có thể ép dùng bộ mạng nhỏ: thêm `--fast` khi chạy `scripts/web_demo.py`, hoặc `-Fast` với `scripts/start_web_demo.ps1`.

## Đã thử và bỏ

- `channels_last`: nhanh hơn ở 51% số khung, tức là không có lợi.
- OpenVINO trên CPU: số đo dao động quá nhiều (166 đến 275 ms), chưa kết luận được.
