# Hai camera: đo khoảng cách miệng–vật bằng cm

Cập nhật 22/12/2026. Code trong tài liệu này do AI viết, nên phải khai báo trong nhật ký và phần khai báo AI. Nhóm cần tự đọc, chạy và giải thích được từng bước dưới đây trước khi đưa vào báo cáo.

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
5. **Kiểm tra bằng đường viền** (`rule_out_near`), cách chính từ 22/12. Bước 2–4 có một lỗi: mỗi camera tự chọn điểm vật gần miệng nhất trong ảnh của mình, nên hai điểm có thể là hai đầu khác nhau của vật. Sai số chiếu lại không phải lúc nào cũng phát hiện được. Cách mới không ghép điểm:
   - Vật phải nằm ở nơi mà mask của **cả hai** ảnh cho phép (visual hull, Laurentini 1994, doi 10.1109/34.273735). `hull_distance` tìm chỗ gần miệng nhất trong vùng đó. Vật thật không thể gần hơn, miễn là mask phủ đủ vật và vị trí miệng đúng.
   - Vùng bàn tay và mặt có thể che vật, phần ngoài ảnh và quãng vật có thể di chuyển giữa hai khung đều được tính là "có thể có vật". Bản thử trả `unknown` khi mask chạm mép ảnh hoặc một ảnh có nhiều ứng viên vật.
   - Kết quả: `far` (chắc chắn xa), `possible` (có thể gần), `unknown` (thiếu bằng chứng, kèm lý do). Chỉ `far` mới được phản biện cảnh báo. Hai trường hợp kia giữ quyết định gốc.
   - **Khi B mất miệng** (`rule_out_from_anchor`): A vẫn cho hướng của miệng. Độ sâu lấy từ mốc 3D gần nhất mà cả hai camera cùng thấy, cộng quãng đầu có thể đã di chuyển. Vật phải bị loại ở mọi vị trí miệng trên đoạn đó mới được kết luận `far`. Mốc quá 0,5 giây, đổi người, ghép lệch hoặc vật sát đầu ở ảnh B thì trả `unknown`.
   - `MouthCheck` chạy hai phiên bản song song trên cùng khung: `both` chỉ quyết khi cả hai thấy miệng, `anchor` thêm trường hợp B mất miệng.
6. **Ghép khung theo thời gian** (`runtime/pairing.py`). Mỗi camera có luồng đọc riêng. Mỗi khung A lấy khung B gần nhất đã đến, mỗi khung B dùng một lần. Giờ ghi được là giờ **nhận** khung, không phải giờ chụp, nên phải đo độ trễ cố định giữa hai camera bằng một nguồn sáng nhấp nháy không đều.
7. **Đo tải và đồng bộ** (`scripts/measure_two_cameras.py`), rồi **thử trực tiếp** (`scripts/stereo_probe.py --offset-ms ...`). Chỉ ghi số liệu, không ghi ảnh.

## Đã kiểm tra được gì

Các số đếm dưới đây mô tả các đợt mô phỏng trước bản vá. Xem [bản nháp sửa lỗi stereo](visef/ban_nhap_sua_loi_stereo.md) để biết ca hồi quy và phạm vi của bản vá.

Tất cả là **mô phỏng** (thanh tròn cạnh miệng, cách camera 900 mm, mask hoàn hảo), không phải camera thật:

| Phép thử | Kết quả |
|---|---|
| Ghép điểm (cách cũ), so với khoảng cách thật | có lượt lệch 96 mm |
| Đường viền, 300 lượt lý tưởng | không lần nào báo xa hơn thực tế |
| Vật ở miệng (0–20 mm), lệch 30 ms ở 1 m/s | bác nhầm 0/120 |
| Vật ở miệng, 40% đầu vật bị che ở B mà không biết | bác nhầm 1/120 |
| Vật ở miệng, camera B chọn vật khác | bác nhầm 3/120 |
| Góc 15–60°, camera B bị xê dịch 0–2° | bác nhầm 0/800 (các góc dùng chung chuỗi ngẫu nhiên, nên không phải 800 ca độc lập) |
| Camera B bị xê dịch 2° | khoảng nửa số lượt gần thành `unknown`, phải hiệu chuẩn lại |
| B mất miệng do đầu quay đi, vật ở miệng 0–20 mm, đầu có thể che vật | bác nhầm 0/240 |
| B mất miệng, vật nằm gần song song đường nối hai camera | bác nhầm 0/480 |
| B mất miệng, vật cách 150 mm | chỉ 16/120 được nhận là `far` với `--head-mm 100`, 74/120 với `--head-mm 0` |
| Vật cách 80 mm | chỉ khoảng một nửa được nhận là `far` |
| Vật cách 150 mm, góc 25–60°, xê dịch dưới 2° | 22–25/25 lượt được nhận là `far` |

Hai script đo và thử trực tiếp đã chạy hết một lượt bằng ảnh giả, chưa chạy với hai camera.

**Chưa đo với camera thật.** Sai số thật phụ thuộc chất lượng hiệu chuẩn, độ lệch thời gian giữa hai khung hình và độ chính xác của điểm miệng hay mask. Phải đo bằng thước trước khi ghi bất kỳ con số nào vào báo cáo.

## Giới hạn hiện tại

- Mới có một webcam. Cần thêm webcam USB thứ hai để chạy.
- Các mức `near_mm` 40, tốc độ tay 1 m/s, sai số miệng 15 mm, lệch viền 15 mm và lệch giờ 50 ms đều là giá trị khởi đầu, **chưa có nguồn và chưa chỉnh**. Tay nhanh hơn 1 m/s thì bảo đảm trên không còn đúng.
- Bộ dò có thể bỏ sót vật thứ hai, khiến mỗi ảnh còn một vật cùng tên dù đã chọn nhầm. Bố trí thử hiện giới hạn một đạo cụ.
- Khi mask mất đầu vật và vùng che cũng không được phát hiện, phép so đường viền có thể bỏ qua phần mất theo hướng đường nối hai camera.
- `--head-mm` (mặc định 100) bỏ qua vật nằm sát đầu ở ảnh B. Trong mô phỏng, tắt nó (0) cũng không gây bác nhầm mà nhận được nhiều ca xa hơn, nhưng đầu thật không phải hình cầu. Chọn giá trị trên dev ngày 24/12.
- Mỗi camera chạy pipeline riêng, nên tốc độ giảm khoảng một nửa so với một camera. Chưa đo.
- Chỉ dùng được với một người trong khung hình. Probe chọn khuôn mặt lớn nhất ở mỗi ảnh.
- Khoảng cách 3D **chưa được nối vào luật cảnh báo**. Nối vào thế nào, và ngưỡng bao nhiêu cm, là quyết định của nhóm dựa trên số đo dev.

## Phép thử trên giá (không cần người)

1. Cố định hai camera, hiệu chuẩn, chụp ảnh và ghi số đo cách bố trí.
2. Thay người bằng một đầu búp bê hoặc ảnh khuôn mặt in ra mà MediaPipe nhận được. Đặt vật ở 0, 5, 10, 20, 30 cm trước miệng, đo bằng thước.
3. Ghi khoảng cách 3D đo được ở mỗi vị trí, cùng khoảng cách 2D của camera 1 để so sánh.
4. Báo sai số trung bình và lớn nhất theo cm. Báo cả các lần bị loại vì sai số chiếu lại.
