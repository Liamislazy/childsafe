# Mạng nhìn vùng miệng

Cập nhật 28/12/2026. Mã: `src/childsafe/vision/mouth_net.py`, cài đặt `mouth_net` và `rules.mouth_net_*` trong `configs/default.yaml`.

Mạng ResNet50 nhìn một ô ảnh quanh miệng và trả lời: không có gì hoặc tay không / đồ ăn uống / vật khác. Khi thấy "vật khác" hai lần trong 1 giây, app báo **vàng**, không bao giờ tự báo đỏ.

**Lợi ích đo được còn nhỏ.** Chạy cả app trên ảnh, mỗi ảnh chấm bằng mạng chưa từng học ảnh đó:

| Ảnh | Số ảnh | Có cảnh báo khi không có mạng | Khi có mạng |
|---|---|---|---|
| Vật không phải đồ ăn ở miệng | 43 | 18 | 20 |
| Không có gì gần miệng | 250 | 44 | 44 |

Trên 47 clip Charades phần dev: số clip có cảnh báo từ 7 lên 8. Clip thêm là một clip ăn, chưa rõ đúng hay nhầm.

Khi chấm riêng mạng, AUC ba lượt là 0,943 / 0,957 / 0,947. Trong app lợi ích ít hơn nhiều vì phần lớn vật mạng nhận đúng thì app đã báo rồi, hoặc app không thấy miệng nên không hỏi mạng.

Giới hạn:
- Định nghĩa "ở miệng" (khung vật cách miệng tối đa 0,06 bề ngang mặt) được siết sau khi xem kết quả của lượt 0. Hai lượt kia chưa xem lúc đó.
- Ảnh là ảnh tĩnh chiếu lặp lại, nên điều kiện "hai lần" gần như luôn đạt. Chưa đo với webcam thật, chưa đo với trẻ em.
- Ngưỡng 0,7 chọn trong vài giá trị tròn trên chính các ảnh trên.

Dữ liệu dạy: ảnh COCO/LVIS có người lớn, vật cắt từ LVIS ghép vào miệng, và khung hình Charades không có cảnh ăn uống. Charades chỉ cho dùng phi thương mại và cấm phát lại dữ liệu, nên ảnh, video và file mạng `models/mouth_v1.pt` không nằm trên GitHub. Thiếu file đó thì app chạy như cũ.
