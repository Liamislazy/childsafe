# Phản hồi nhanh hơn (23/12/2026)

**Câu hỏi:** từ lúc vật tới miệng đến lúc báo NGUY HIỂM mất bao lâu, và chậm ở đâu?

## Nguyên nhân

Mỗi khung trên laptop demo (RTX 3050, chip bị giữ ở 68% tốc độ) mất khoảng 0,2 giây, có khung 0,3 giây. Ba thứ cộng lại làm cảnh báo chậm hoặc không lên:

1. **Lịch sử bị xoá liên tục.** Hai khung cách nhau quá 0,25 giây thì app đếm lại từ đầu.
2. **Khung trễ bị bỏ.** Khung nào có kết quả sau 0,25 giây bị vứt cả, nên khoảng cách tới khung sau càng dài.
3. **Các bước xếp hàng.** Mô hình mặt và tay đợi YOLO xong mới chạy. Độ nét của cả khung hình bị tính lại cho từng người không thấy mặt, mỗi lần 20 ms.

## Đã đổi

| Phần | Trước | Sau |
|---|---|---|
| Khoảng cách tối đa giữa hai khung (`temporal.max_gap_s`) | 0,25 giây | 0,5 giây |
| Tuổi tối đa của kết quả (`runtime.stale_frame_s`) | 0,25 giây | 0,5 giây |
| Ngừng các lượt nhìn thêm (`runtime.extra_work_s`) | 0,25 giây | 0,25 giây |
| Cửa sổ xác nhận (`temporal.window_s`) | 0,33 giây | 0,75 giây |
| Nhịp mất vật được bỏ qua (`temporal.dropout_grace_s`) | 0,3 giây | 0,6 giây |
| Thời gian ở gần miệng để báo (`rules.dwell_danger_s`) | 0,5 giây, tính sau khi xác nhận | 0,4 giây, tính từ khung đầu tiên ở gần (`temporal.dwell_from_first_near`) |
| Tìm mặt và tay | sau YOLO | cùng lúc với YOLO, tại chỗ người đó đứng ở khung trước. Người đã đi chỗ khác thì tìm lại |
| Độ nét cả khung hình | tính cho từng người | tính một lần |

Phiên hai camera giữ giới hạn riêng (0,6 và 0,7 giây). Mô phỏng cho thấy nới thêm cửa sổ ở đó không có lợi.

## Kết quả

**Tốc độ thật.** Video webcam cũ của nhóm, 60 khung, có 2 đến 4 người trong hình, YOLO11m, bốn lượt mỗi bản, bỏ 5 khung đầu:

| | Trung vị mỗi khung, bốn lượt | 10% chậm nhất | Khung bị bỏ, trên 55 |
|---|---|---|---|
| Trước | 191, 199, 215, 214 ms | trên 238–262 ms | 8, 11, 15, 17 |
| Sau | 160, 151, 183, 180 ms | trên 212–247 ms | 0, 0, 0, 0 |

Cộng 60 khung: người 143 và 143, khuôn mặt 59 → 60, bàn tay 13 → 18, vật 22–23 → 23–24. Tâm khuôn mặt lệch trung vị 1 điểm ảnh. Các số này chỉ cho biết không thấy ít đi, chưa có nhãn để nói đúng hơn.

Một lượt thứ năm của bản mới không tính vào bảng: lúc khởi động app thấy card chậm nên tự chọn YOLO11s. Lượt đó 161 ms, nhưng chỉ thấy 17 vật. Vì vậy trước khi demo nên xem trang đang chạy YOLO nào.

**Độ trễ cảnh báo, bằng mô phỏng.** Tay cầm điện thoại đưa lên miệng rồi giữ ở đó, dùng đúng luật của app. Luật được chọn trên một bộ chuyển động, bảng dưới là bộ khác, 100 lượt mỗi ô:

| Nhịp khung | Luật | Trung vị | 10% chậm nhất | Không báo |
|---|---|---|---|---|
| 0,16 giây | trước | 1,11 giây | trên 2,39 giây | 1% |
| 0,16 giây | sau | 0,76 giây | trên 1,08 giây | 0% |
| 0,22 giây | trước | quá nửa số lượt không báo hoặc báo rất muộn | | 50% |
| 0,22 giây | sau | 0,87 giây | trên 1,49 giây | 0% |

## Cái giá

- Vật chỉ chạm miệng 0,2 giây rồi rời đi: trước báo 0–1%, nay 11–13%.
- Tay ở miệng và YOLO nhìn nhầm ra vật trong 30% số khung: trước 0–2%, nay 2–5% số lượt 5 giây.
- Vật lướt ngang miệng không dừng, và tay gãi tai, vuốt tóc: 0% ở cả hai bản.
- Kết quả trên màn hình có thể cũ tới 0,5 giây thay vì 0,25.

Tất cả là mô phỏng. **Số báo nhầm mỗi giờ với người thật chưa đo.** Nếu demo báo nhầm nhiều, đặt `dwell_danger_s` về 0,5: mô phỏng cho trung vị 0,87 và 0,98 giây, chạm nhanh còn 3–7%.

## Đã thử, không dùng

- **YOLO nửa độ chính xác (FP16):** không nhanh hơn trên máy này (363 so với 338 ms với bản m, đo xen kẽ lúc máy đang bận).
- **Báo trước khi chạm miệng** (`vision/intent.py`): có sẵn, nhưng video hiện có quá ít khung thấy cả mặt lẫn tay nên chưa kiểm được. Chưa nối vào app.

## Nguồn tham khảo

Đã kiểm tên bài và DOI. Mới đọc tóm tắt, chưa đọc toàn văn.

- Li và cộng sự, *Towards Streaming Perception*, 2020, [10.1007/978-3-030-58536-5_28](https://doi.org/10.1007/978-3-030-58536-5_28): nên chấm độ trễ và độ đúng cùng nhau.
- *AdaVP*, ICDCS 2020 ([bản PDF](https://sites.ucmerced.edu/files/wdu/files/icdcs_2020_adavp.pdf)): cho bước nhận vật và bước theo dõi chạy song song trên điện thoại.
- Page, *Continuous Inspection Schemes*, 1954, [10.1093/biomet/41.1-2.100](https://doi.org/10.1093/biomet/41.1-2.100), và Moustakides, 1986, [10.1214/aos/1176350164](https://doi.org/10.1214/aos/1176350164): phát hiện thay đổi nhanh nhất với mức báo nhầm cho trước. Đây là hướng thay cho mốc thời gian cố định, cần bản ghi thật có nhãn để khớp.

Bài kiểm tra: `tests/test_fast_response.py`.
