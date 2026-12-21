# Hai camera: đo khoảng cách miệng–vật bằng cm

Ghi chú 21/12/2026. Code trong tài liệu này do AI viết, nên phải khai báo trong nhật ký và phần khai báo AI. Nhóm cần tự đọc, chạy và giải thích được từng bước dưới đây trước khi đưa vào báo cáo.

## Vì sao cần camera thứ hai

Một camera chỉ cho ảnh 2D. Cầm bút trước mặt cách 30 cm, trên ảnh bút vẫn có thể che đúng lên miệng, nên hệ thống không phân biệt được "vật ở miệng" với "vật ở trước miệng". Hệ thống hiện tại đo khoảng cách theo **bề rộng mặt trên ảnh**, không phải theo cm.

Camera thứ hai đặt ở góc khác sẽ thấy vật lệch sang một bên so với miệng. Với hai ảnh và vị trí của hai camera, ta tính được toạ độ 3D của miệng và của đầu vật, rồi lấy khoảng cách giữa chúng bằng mm.

## Các bước

1. **Hiệu chuẩn** (`scripts/calibrate_stereo.py`). In một bàn cờ (mặc định 9×6 góc trong) và đo cạnh một ô bằng thước. Cầm bàn cờ sao cho cả hai camera cùng thấy, bấm SPACE để giữ một tư thế, làm khoảng 20 tư thế ở gần, xa, trái, phải, nghiêng.
   - `cv2.calibrateCamera` tìm thông số riêng của từng camera: tiêu cự, tâm ảnh, độ méo ống kính.
   - `cv2.stereoCalibrate` tìm vị trí của camera 2 so với camera 1: phép xoay R và phép dời T, đơn vị mm.
   - 4 tư thế cuối không dùng để tính. Script dùng chúng để kiểm tra sai số trên dữ liệu chưa thấy (`holdout_mean_reproj_px`).
2. **Lấy điểm trên mỗi ảnh.** Pipeline giờ xuất thêm:
   - `mouth_x, mouth_y`: tâm của 4 điểm miệng MediaPipe.
   - `object_tip_x, object_tip_y`: điểm của mask vật gần miệng nhất, đúng là một pixel camera nhìn thấy, không đoán thêm.
3. **Tính toạ độ 3D** (`src/childsafe/vision/stereo.py`, hàm `triangulate`). Mỗi điểm ảnh tương ứng với một tia đi ra từ camera. Hai tia từ hai camera cắt nhau, hoặc gần cắt nhau, tại vị trí thật của điểm đó (`cv2.triangulatePoints`).
4. **Kiểm tra sai số chiếu lại.** Chiếu điểm 3D vừa tính ngược lại vào từng ảnh và so với pixel đã đo. Nếu lệch quá 8 px thì hai pixel có lẽ không phải cùng một điểm (sai người, sai vật, hoặc camera đã bị xê dịch), nên **không dùng** kết quả. Ngưỡng 8 px là giá trị khởi đầu, chưa chỉnh.
5. **Thử trực tiếp** (`scripts/stereo_probe.py`). Cửa sổ hiện hai ảnh, khoảng cách 2D theo bề rộng mặt và khoảng cách 3D theo cm. Chỉ ghi số liệu ra CSV, không ghi ảnh.

## Đã kiểm tra được gì

`tests/test_stereo.py` có 5 test trên **dữ liệu giả lập**, không phải camera thật:

- tính lại đúng một điểm 3D đã biết;
- vật cách miệng 300 mm, nằm đúng trên tia nhìn của camera 1 (camera 1 thấy vật che miệng), vẫn được đo ra 300 mm;
- vật ở môi, cách tâm miệng 15 mm, đo ra 15 mm;
- hai điểm không khớp nhau bị loại nhờ sai số chiếu lại;
- hiệu chuẩn từ 15 tư thế bàn cờ giả lập tìm lại được khoảng cách 400 mm giữa hai camera, sai số dưới 2%.

**Chưa đo với camera thật.** Sai số thật phụ thuộc chất lượng hiệu chuẩn, độ lệch thời gian giữa hai khung hình và độ chính xác của điểm miệng hay mask. Phải đo bằng thước trước khi ghi bất kỳ con số nào vào báo cáo.

## Giới hạn hiện tại

- Mới có một webcam. Cần thêm webcam USB thứ hai để chạy.
- Hai camera được đọc lần lượt trong cùng một vòng (`grab` cả hai rồi mới `retrieve`), nên vẫn lệch nhau vài chục ms. CSV ghi lại `frame_gap_ms`.
- Mỗi camera chạy pipeline riêng, nên tốc độ giảm khoảng một nửa so với một camera. Chưa đo.
- Chỉ dùng được với một người trong khung hình. Probe chọn khuôn mặt lớn nhất ở mỗi ảnh.
- Khoảng cách 3D **chưa được nối vào luật cảnh báo**. Nối vào thế nào, và ngưỡng bao nhiêu cm, là quyết định của nhóm dựa trên số đo dev.

## Phép thử trên giá (không cần người)

1. Cố định hai camera, hiệu chuẩn, chụp ảnh và ghi số đo cách bố trí.
2. Thay người bằng một đầu búp bê hoặc ảnh khuôn mặt in ra mà MediaPipe nhận được. Đặt vật ở 0, 5, 10, 20, 30 cm trước miệng, đo bằng thước.
3. Ghi khoảng cách 3D đo được ở mỗi vị trí, cùng khoảng cách 2D của camera 1 để so sánh.
4. Báo sai số trung bình và lớn nhất theo cm. Báo cả các lần bị loại vì sai số chiếu lại.
