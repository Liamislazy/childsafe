# Bản nháp sửa hai lỗi hợp nhất camera

## Hiện trạng tại `82a5982`

- Hai thanh cùng nhãn ở hai độ sâu khác nhau có thể cho đường viền gần như trùng về mặt epipolar, dù A và B chọn hai vật khác nhau. `same_name` và phép so đường viền hiện cho phép trả `far` trong ca mô phỏng này.
- Khi 40% đầu thanh ở sát miệng bị che trong ảnh B dọc hướng epipolar, phần viền còn lại có thể vẫn khớp. Phép kiểm hiện tính vùng bàn tay có mốc và dùng mốc 3D để dự phòng khi mất miệng. Vùng mặt quan sát được chưa được đưa vào vùng che. Một ca mô phỏng như vậy trả `far` ở cả hai nhánh.

## Phạm vi bản vá

1. Dùng số vật phát hiện và số vật gán cho người trong mỗi ảnh để giới hạn phép thử ở một vật rõ ràng mỗi góc. Khi có thêm ứng viên hoặc gán vật mơ hồ, trả `unknown` trước khi tính khoảng cách.
2. Đưa hộp mặt từ mốc quan sát được vào vùng có thể che vật, cùng với vùng bàn tay. Nếu mask chạm mép ảnh, ghi `unknown` vì có thể bị cắt. Áp dụng cùng điều kiện cho nhánh hai miệng và nhánh dùng mốc cũ.
3. Kiểm tra lại hai ca lỗi bằng dữ liệu mô phỏng cố định. Giữ ca vật xa thấy rõ để kiểm tra phép thử vẫn trả `far`. Kiểm tra chuỗi ghi nhận kết quả đến tệp chấm.

## Kết quả kiểm thử bản vá

| Ca mô phỏng | Đầu ra sau khi sửa |
|---|---|
| Hai thanh cùng nhãn, ảnh B có hai ứng viên | `unknown` khi B thấy miệng và khi dùng mốc cũ |
| Mất 40% đầu thanh ở ảnh B, vùng mặt che phần mất | `possible` khi B thấy miệng và khi dùng mốc cũ |
| Cùng một thanh ở xa, thấy rõ trong hai ảnh | `far` |

## Giới hạn khi đọc kết quả

- Một vật được phát hiện ở mỗi ảnh vẫn có thể là hai vật khác nhau nếu bộ dò bỏ sót vật còn lại. Chỉ thử với một đạo cụ trong bố trí đã định.
- Hộp mặt và vùng bàn tay là vùng che khả dĩ. Khi phần che không được mô hình quan sát, vẫn có thể thiếu bằng chứng.
- Phép kiểm stereo ghi quyết định giả định. Đánh giá trước khi dùng với cảnh báo thật cần các phiên độc lập có nhãn và đo lại trên thiết bị.
