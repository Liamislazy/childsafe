# Hai camera: đo khoảng cách miệng–vật bằng cm

Cập nhật 23/12/2026. Code trong tài liệu này do AI viết, nên phải khai báo trong nhật ký và phần khai báo AI. Nhóm cần tự đọc, chạy và giải thích được từng bước dưới đây trước khi đưa vào báo cáo.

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

## Chạy hai camera trên trang demo

1. Cắm webcam USB, mở demo như bình thường (`scripts/start_web_demo.ps1`), vào `localhost:8000`.
2. Chọn **Camera** là camera thứ nhất và **Camera thứ hai** là camera còn lại. Để "Không dùng" thì demo chạy y như bản một camera.
3. Bấm **Bật camera**. Hai hình hiện cạnh nhau, mỗi hình có khung nhận diện riêng.

Cách ra cảnh báo:

- **Một camera thấy nguy hiểm là báo.** Mức cao hơn thắng, kể cả thông báo gửi về điện thoại. Không cần hiệu chuẩn.
- **"Bình thường" cần có bằng chứng.** Phải có một camera đánh giá được ít nhất bằng số người mà camera kia nhìn thấy. Nếu không thì trang hiện "không kết luận".
- **Khoảng cách miệng–vật bằng cm** chỉ hiện khi đã hiệu chuẩn (lấy file mới nhất trong `outputs/stereo/`). Camera 1 và camera 2 phải đúng thứ tự lúc hiệu chuẩn; chọn ngược thì trang báo không khớp. Số cm chỉ để xem, **không** làm tăng hay giảm cảnh báo.

Khi có sự cố:

- Camera thứ hai bị rút hoặc không gửi hình: trang tự chạy tiếp bằng camera 1 và ghi rõ lý do.
- Máy không kịp (12 lượt liền bị trễ, hoặc hơn nửa số 30 lượt gần nhất): trang tự chuyển về một camera.

Tốc độ đo ngày 23/12/2026 trên laptop demo (RTX 3050, CPU đang bị giữ ở khoảng 68% tốc độ). Tính từ lúc chụp hình tới lúc trang nhận kết quả, bằng Chrome với camera ảo phát ảnh người lớn, mỗi lần đo 9–12 giây:

| Người trong mỗi hình | Một camera | Hai camera |
|---|---|---|
| 1 người | 222 và 253 ms | 343 và 522 ms |
| 2 người | 298 và 315 ms | 487 và 484 ms |

Mỗi ô là trung vị của hai lần đo. Hai lần khác nhau vì máy tự đổi từ YOLO lớn sang YOLO nhỏ khi quá trễ: lần nhanh ở hàng 1 người nhiều khả năng là lúc đã đổi. Với hai camera, 10% lượt chậm nhất từ 448 đến 720 ms.

Hai camera chậm hơn khoảng 1,5 đến 2 lần. Hai phía chạy song song và dùng chung một bộ YOLO, một bộ phân loại.

Vì chậm hơn nên phiên hai camera có giới hạn riêng: hình được phép cũ tới 0,6 giây (một camera: 0,25), hai lượt cách nhau tới 0,7 giây (một camera: 0,25), và luật "cầm dao trong tay" xét trong 1,4 giây (một camera: 0,6). Ba số này chọn theo tốc độ máy.

**Lưu ý cho bản một camera:** khi CPU bị giữ ở 68%, có hai người trong hình thì một lượt mất khoảng 300 ms, vượt giới hạn 250 ms, nên gần như hình nào cũng bị bỏ (27/28 ở lần đo cuối) và trang hiện "chưa có kết quả mới". Với một người, 13/35 hình bị bỏ. Trước khi demo phải cắm sạc chính hãng và chọn chế độ quạt nhanh.

**Chưa đo:** tỉ lệ bỏ sót và báo nhầm khi dùng hai camera. Vì camera nào báo cũng tính, báo nhầm có thể tăng. Không được viết trong báo cáo rằng hai camera chính xác hơn cho tới khi có số đo.

Số liệu của hai camera nằm ở hai file riêng (nút "Tải số liệu phiên" và "Tải số liệu camera 2"), vì các chỉ số hiện có được định nghĩa cho một camera.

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

- Hai camera hiện có là camera sẵn trong laptop và một webcam USB. Chưa hiệu chuẩn lần nào.
- Các mức `near_mm` 40, tốc độ tay 1 m/s, sai số miệng 15 mm, lệch viền 15 mm và lệch giờ 50 ms đều là giá trị khởi đầu, **chưa có nguồn và chưa chỉnh**. Tay nhanh hơn 1 m/s thì bảo đảm trên không còn đúng.
- Bộ dò có thể bỏ sót vật thứ hai, khiến mỗi ảnh còn một vật cùng tên dù đã chọn nhầm. Bố trí thử hiện giới hạn một đạo cụ.
- Khi mask mất đầu vật và vùng che cũng không được phát hiện, phép so đường viền có thể bỏ qua phần mất theo hướng đường nối hai camera.
- `--head-mm` (mặc định 100) bỏ qua vật nằm sát đầu ở ảnh B. Trong mô phỏng, tắt nó (0) cũng không gây bác nhầm mà nhận được nhiều ca xa hơn, nhưng đầu thật không phải hình cầu. Chọn giá trị trên dev ngày 24/12.
- Công cụ đo `stereo_probe.py` chạy mỗi camera một pipeline riêng, tốc độ chưa đo. Trang demo dùng chung mạng nhận diện, số đo ở mục trên.
- Chỉ dùng được với một người trong khung hình. Probe chọn khuôn mặt lớn nhất ở mỗi ảnh.
- Khoảng cách 3D **chưa được nối vào luật cảnh báo**. Nối vào thế nào, và ngưỡng bao nhiêu cm, là quyết định của nhóm dựa trên số đo dev.

## Phép thử trên giá (không cần người)

1. Cố định hai camera, hiệu chuẩn, chụp ảnh và ghi số đo cách bố trí.
2. Thay người bằng một đầu búp bê hoặc ảnh khuôn mặt in ra mà MediaPipe nhận được. Đặt vật ở 0, 5, 10, 20, 30 cm trước miệng, đo bằng thước.
3. Ghi khoảng cách 3D đo được ở mỗi vị trí, cùng khoảng cách 2D của camera 1 để so sánh.
4. Báo sai số trung bình và lớn nhất theo cm. Báo cả các lần bị loại vì sai số chiếu lại.
