# Nhật ký hỗ trợ AI (bản nháp)

Bản nháp do Claude lập từ lịch sử mã nguồn và phiên làm việc. Nhóm phải kiểm tra, bổ sung các lần dùng AI khác và tự điền cột "Nhóm đã làm". Đừng nộp khi còn ô trống.

| Ngày | AI đã làm | Nhóm đã làm (đọc hiểu, sửa, quyết định) |
|---|---|---|
| 21/12/2026 | Viết mã tính khoảng cách 3D từ hai camera, công cụ hiệu chuẩn và công cụ thử trực tiếp. Viết test mô phỏng. | |
| 21/12/2026 | Chạy lại bộ dò trên video 24 giây có sẵn với 4 cấu hình và đếm số dòng. | |
| 22/12/2026 | Tìm lỗi ghép nhầm đầu vật trong mã ngày 21/12. Thay bằng phép kiểm đường viền từ hai ảnh. | |
| 22/12/2026 | Viết phần ghép khung, đo tải, đo lệch giờ, và phép kiểm khi camera B mất miệng theo mô tả ngày 24/12 trong kế hoạch của nhóm. | |
| 22/12/2026 | Viết công cụ kiểm hiệu chuẩn, xáo thứ tự lượt, chấm cặp, chấm sự kiện và phiếu 27/12. Mức đạt để trống cho nhóm điền. | |
| 22/12/2026 | Viết hướng dẫn chạy và bản nháp nhật ký này. | |
| 22/12/2026 | Tìm phần chạy chậm trên máy yếu giả lập (tắt GPU, 4 nhân tiết kiệm điện). Nạp sẵn model lúc khởi động, chạy song song model mặt và tay, tính độ sáng và độ nét bằng OpenCV. So 22 khung với bản cũ: cảnh báo giống nhau. Thử `channels_last` thấy không nhanh hơn nên bỏ. | |
| 22/12/2026 | Thêm cách chạy bộ dò trên GPU tích hợp của Intel (OpenVINO), tự quay về PyTorch khi lỗi. So trên 240 ảnh Open Images và 22 khung video. | |
| 22/12/2026 | Tìm bài báo, đề xuất kiến trúc hợp nhất nhiều mạng và nhiều góc nhìn, viết phép hiệu chuẩn giới hạn bỏ sót theo vật, chạy đánh giá trên điểm số đã lưu. Bản mô tả ở `docs/visef/kien_truc.md`. | |
| 22/12/2026 | Viết bộ dự đoán vật sắp tới miệng (47 bộ lọc Kalman), bộ mô phỏng cử động tay, thuật toán bầy sói xám và hai cách so sánh; tinh chỉnh và chấm trên mô phỏng. Tìm mẫu webcam. | |
| 22/12/2026 | Tìm kỹ thuật mới, viết bộ nhớ mẫu (nhận vật theo ảnh mẫu), phát hiện và sửa lỗi app chỉ nhìn khúc giữa của vật dài, đo trên ảnh Open Images, so YOLO26 với YOLO11. Đo webcam mới, sửa cách mở webcam để đạt 30 hình/giây, thêm ô chọn camera trên trang demo. Tìm nguyên nhân demo bỏ sót vật (kết quả trễ quá 0,25 giây bị loại) và tắt việc Windows giảm tốc chương trình chạy nền. | |
| Đợt rà bản `82a5982` | Codex tái hiện hai ca stereo bằng mô phỏng, viết bản nháp, thêm điều kiện kiểm tra ứng viên và vùng che, bổ sung kiểm thử hồi quy. | |
| 23/12/2026 | Chạy qua đêm theo yêu cầu của nhóm. Chọn và tải 51.800 vật từ Open Images và COCO (bỏ ảnh gắn nhãn hoặc lời tả có trẻ em), viết cách cắt ảnh có bối cảnh, huấn luyện ConvNeXt-Small và MobileNetV3 trên Colab, bốn mạng so sánh trên Kaggle. Viết "ý kiến thứ hai" cho khung YOLO yếu và luật cộng xác suất các tên nguy hiểm; khớp trọng số, ngưỡng và chọn mạng trên bài nháp; chấm một lần trên phần để dành. Tìm lỗi làm chậm và sửa, cho app tự đổi sang YOLO nhỏ khi bị trễ, tắt bộ nhớ mẫu với mạng mới. | |
| 23/12/2026 | Thêm phần phụ huynh trả lời thông báo, nhắc lại khi không ai trả lời, báo khi laptop mất liên lạc; viết điện thoại giả lập để thử trên laptop. Sửa hai lỗi: gửi trượt vì mạng thì mất cảnh báo, và một điện thoại lỗi làm các máy khác không nhận được. AI chọn các mốc 30 giây và 60 giây, nhóm cần xem lại. Chưa thử trên điện thoại thật. | |
| 23/12/2026 | Làm lại phần liên kết điện thoại cho người lớn tuổi: mỗi màn hình một việc, laptop chỉ theo từng bước, tự gửi thông báo thử. Chưa thử với người lớn tuổi, nhóm cần tự thử và ghi lại. | |
| 23/12/2026 | Đồng bộ thư mục `childsafe` lên `main` (`ae22062`), giữ lại bản vá stereo 22/12, sửa đường dẫn Python 3.12 trong `.venv/pyvenv.cfg`, cập nhật `docs/visef/ke_hoach.md`, `docs/visef/huong_dan_22_27_12.md`, `measure_two_cameras.py` và `score_two_cameras.py` theo Google Doc (mốc 09/01–15/01/2027, chuyển đo tải/đồng bộ sang `23/`). | |
| 23/12/2026 | Thêm chế độ hai camera vào trang demo: hai hình cạnh nhau, camera nào thấy nguy hiểm cũng báo, hiện khoảng cách bằng cm nếu đã hiệu chuẩn. AI chọn giới hạn thời gian riêng cho hai camera (0,6; 0,7 và 1,4 giây) theo tốc độ máy. Tìm mặt và tay của nhiều người cùng lúc thay vì lần lượt, kết quả giống hệt nhưng nhanh hơn. Chưa đo tỉ lệ bỏ sót và báo nhầm với hai camera thật, nhóm cần đo. | |
| 23/12/2026 | Nhóm yêu cầu phân loại vật có hại và không có hại, ví dụ bé uống nước bằng cốc thì không báo. AI xếp 80 tên của YOLO vào bốn mức, viết luật và test, ghi lý do ở `docs/phan_loai_vat.md`. AI cũng sửa lỗi báo NGUY HIỂM khi điểm nhận dạng đồ ăn tụt trong một khung. Lý do không có nguồn là suy luận, hai nguồn chưa đọc được. Nhóm cần duyệt bảng và đo báo nhầm khi uống nước thật. | |
| 23/12/2026 | Nhóm yêu cầu app phản hồi nhanh hơn. AI đo từng bước, tìm ra lịch sử bị xoá vì giới hạn 0,25 giây, cho mô hình mặt và tay chạy cùng lúc với YOLO, viết mô phỏng và test. AI chọn các mốc thời gian mới (0,5; 0,75; 0,6 và 0,4 giây) bằng mô phỏng, chưa có người thật. Nhóm cần tự thử, đếm báo nhầm và chốt lại các mốc này. | |
| 23/12/2026 | Nhóm thử webcam, thấy app gọi nhầm vật thành máy sấy và yêu cầu sửa. AI đọc số liệu của phiên thử (không xem hình), tìm ra app đếm lại từ đầu mỗi khi YOLO đổi tên, viết phần giữ một tên cho một vật và test, đo thêm trên ảnh Open Images. AI chọn các số 1 giây và 50% chồng nhau, chưa tinh chỉnh. Nhóm cần thử lại và ghi rõ đã cầm vật gì. | |
| 24/12/2026 | Vá 4 lỗi đo & chấm hai camera sau phiên phản biện Antigravity–Codex: chấm delta `anchor − both` cho tiêu chí B mất miệng và đặt `both` mặc định (`score_two_cameras.py`, `two_camera.py`), tách cặp phân biệt thật `(possible, far)` khỏi `(unknown, far)`, tách cảnh báo cầm vật sắc (`held in hand`) khỏi gần miệng, bổ sung lệch thô và tỉ lệ loại (`measure_two_cameras.py`), ghi đối chứng biến thể đếm vật cùng nhãn + `b_mask_stable` + `b_done_ms` và dùng chung mạng giữa hai cam (`pipeline.py`, `two_view.py`, `stereo_probe.py`). Viết thêm `scripts/collect_v3det_names.py`, notebook `notebooks/childsafe_colab_pro_upgrade.ipynb`, công cụ thu-chấm mù trực tiếp 1–2 camera kèm điện thoại thật `scripts/live_eval_session.py` và script chấm độ tụt miền ảnh đồ vật thật `scripts/evaluate_real_objects.py`. Bổ sung 3 đột phá phần mềm có kiểm chứng mô phỏng (`scripts/benchmark_breakthroughs.py`): đối chứng giao điểm 3D toàn cục & biên cụt mũi dọc epipolar (`vision/stereo.py`) + hợp nhất 2 góc nhìn theo độ quan sát (`vision/multiview_fusion.py`), bộ phát hiện thay đổi tối ưu CUSUM liên tục (`alerts/cusum.py`) tích hợp độ há miệng (`vision/geometry.py`, `vision/intent.py`), và cổng Conformal PAC cấp vật + thích nghi trực tuyến ACI (`classifier/conformal.py`) + phục hồi mặt góc cao/ánh sáng yếu (`vision/head_recovery.py`, `vision/people.py`, ROI thân trên trong `pipeline.py`). Chưa chạy trên camera thật hay Colab. | |

## Việc AI không làm

- Không đo với hai camera thật, không gán nhãn, không kết luận. Trọng số và ngưỡng của "ý kiến thứ hai" (23/12) do AI khớp trên bài nháp; các mốc thời gian của cảnh báo (23/12) do AI chọn bằng mô phỏng, chờ nhóm thử và chốt.
- Mọi con số trong `docs/stereo_hai_camera.md` là mô phỏng, không được ghi vào báo cáo như kết quả đo.

## Nhóm cần tự giải thích được

1. Vì sao một camera không phân biệt được vật ở miệng với vật ở trước miệng.
2. Hiệu chuẩn tìm ra những gì, và vì sao phải kiểm ở vị trí mới bằng thước.
3. Vì sao phép kiểm chỉ được nói "chắc chắn xa", còn lại phải giữ cảnh báo gốc.
4. Hai khung hình lệch giờ gây sai thế nào, và phép kiểm chừa sai số ra sao.
5. Khi B mất miệng, độ sâu của miệng lấy từ đâu và vì sao có hạn dùng.
