# Kịch bản trình diễn có kiểm soát

Chỉ người lớn đã đồng ý hoặc ma-nơ-canh. Đạo cụ mềm/đầu tù, lớn, không nuốt được;
dừng trước miệng. Xác nhận quy trình với giáo viên trước khi thu dữ liệu người.
Không dùng video trẻ hoặc gây/diễn bằng cách nín thở, nghẹn.

## Trước khi trình diễn

- Ghi máy, camera, độ phân giải ảnh trả về, tên/hash classifier và detector thực tế.
- Mở ứng dụng local, đọc phần phạm vi hỗ trợ. Camera chỉ bật khi người dùng chủ động chọn.
- Kiểm tra tốc độ, không tăng `max_gap_s` chỉ để làm cảnh báo xuất hiện.
- Phân công một người thao tác và một người ghi nhãn độc lập. Nhãn theo hành động,
  không theo màu cảnh báo. Nếu không biết tình huống, ghi uncertain.
- Lưu các tệp số trước khi reset. Nếu phiên dùng để đánh giá, chuẩn bị manifest trước.

## Trình tự ngắn dành cho giám khảo

| Cảnh | Hành động | Điều cần quan sát | Không hứa trước |
|---|---|---|---|
| Khởi động | Camera chưa bật | Không tự truy cập camera; xem model và phạm vi | Suy luận model đã kiểm chứng trên trẻ |
| Nền thường | Tay/vật ở xa vùng miệng | Mức nguy cơ và khả năng quan sát được hiển thị riêng | Mọi nhãn safe đều an toàn |
| Tiến gần | Đạo cụ thuộc loại đã hỗ trợ tiến gần, dừng trước miệng | Vùng vật, khoảng cách 2D, bằng chứng theo thời gian và cảnh báo nếu đủ điều kiện | Đạo cụ chắc chắn được model nhận ra |
| Nhiễu | Tay chạm má/cằm, không có vật mục tiêu | Báo riêng nghi ngờ và nguy cơ cao; ghi mọi báo nhầm | CAUTION là DANGER đúng |
| Che khuất | Mất mặt/tay/vật, rồi quan sát lại | Không tự suy ra an toàn hay tích lũy tiếp xúc từ mốc cũ | Quay lưng vẫn xác nhận được hành động bị che |
| Kết thúc | Đóng marker, tắt camera, xuất ba tệp số | Phiên kết thúc rõ; không trộn số liệu sau reconnect | Phiên demo đã là kiểm thử độc lập |

Không dựng cảnh hoặc đổi nhãn chỉ để demo có màu đỏ. Nếu vật không được tìm thấy,
trình bày đúng thất bại và phân biệt lỗi detector, mốc, classifier, tốc độ hoặc luật.

## Mô phỏng cảnh báo bằng phím tắt (khi không được mang dao/kéo)

Trang web demo có chế độ mô phỏng để cho giám khảo xem giao diện cảnh báo trông thế nào.
Nhấn `Alt+H` để xem bảng phím; chạy được cả khi camera tắt.

| Phím | Cảnh | Mức hiển thị |
|---|---|---|
| `Alt+Q` | Dao trên tay | NGUY CƠ CAO |
| `Alt+W` | Kéo trên tay | NGUY CƠ CAO |
| `Alt+R` | Đồ ăn gần miệng (không kêu, không gửi điện thoại; hệ thống thật vẫn báo CẦN CHÚ Ý) | AN TOÀN |
| `Alt+T` | Vật chưa rõ gần miệng; để yên 5 giây thì leo thang thành báo khẩn | CẦN CHÚ Ý → báo khẩn |
| `Alt+Y` / `Esc` | Tắt mô phỏng, quay lại kết quả thật | |
| `Alt+P` | Bật/tắt gửi bản mô phỏng tới điện thoại | |

Vàng và đỏ khác nhau ở mức gấp, không phải ở chỗ có báo hay không: vàng vẫn tới điện thoại
(rung 3 nhịp ngắn, nằm trên màn hình tới khi bấm; app Android dùng âm thông báo thường), đỏ dùng
chuông báo thức và rung dài. Vàng kéo dài quá `phone_alerts.caution_escalate_s` (5 giây, chưa hiệu
chỉnh) được gửi thêm một lần như đỏ; mức ghi trong số liệu vẫn là vàng. Bữa ăn (đồ ăn gần miệng,
cầm nĩa), tay che miệng và tay gần mặt không có vật không leo thang.

- Khi camera bật, tên vật của cảnh (dao, kéo…) được gắn lên khung và viền của vật thật mà camera
  thấy gần miệng nhất, nên chữ đi theo đạo cụ đang cầm. Không thấy vật nào thì vẽ một khung giả
  vào tay (hoặc cạnh miệng) của người thật trong khung.
- Bản demo này (repo riêng) **không hiện chữ MÔ PHỎNG** trên màn hình hay điện thoại.
  Người trình bày nói rõ với giáo viên đây là mô phỏng giao diện, không phải model nhận ra vật.
- Lý do và hướng dẫn hiển thị lấy đúng câu của cảnh báo thật (`src/childsafe/web/simulation.py`).
- Cảnh mô phỏng không đi qua bộ xử lý cảnh báo, không ghi vào `camera_session.csv`,
  nhãn hay thời gian chờ của cảnh báo điện thoại thật. Điện thoại nhận tối đa một bản
  mô phỏng mỗi 5 giây.
- Không dùng phiên có mô phỏng làm bằng chứng hiệu năng; phần đo thật vẫn theo mục dưới.

## Đánh giá khác với trình diễn

Thu dev để xem lỗi; chốt cấu hình rồi thu test mới bằng người/phiên độc lập theo
hướng dẫn runtime. Giữ cả sự kiện bị che/mất quan sát trong recall tổng. Có thời
gian nền được ghi rõ `non_event` để tính báo nhầm/giờ; thời gian uncertain không
được tính âm tính. CAUTION và DANGER có bảng riêng. So sánh đường cơ sở theo
cùng sự kiện; muốn so ở cùng recall phải chọn ngưỡng trên dev trước.

Ma-nơ-canh hoặc đạo cụ có thể không giống ảnh model đã học. Kết quả với đạo cụ
chỉ mô tả đạo cụ và người lớn trong phiên đó; không chuyển thành hiệu quả ở trẻ.
