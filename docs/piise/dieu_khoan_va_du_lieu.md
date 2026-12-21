# Điều khoản, dữ liệu và quyền sử dụng (tài liệu ôn cho hội đồng)

Điều khoản đầy đủ: trang `/terms` (`src/childsafe/web/static/terms.html`), phiên bản 2026-12-06.
Trang chính hỏi đồng ý trước lần bật camera đầu tiên; đồng ý chỉ lưu trong trình duyệt (localStorage),
rút lại được ở cuối trang `/terms`. App Android hỏi đồng ý khi mở lần đầu và trước khi bật máy camera
(`android/app/src/main/kotlin/vn/childsafe/app/Terms.kt`); không đồng ý thì app đóng. Đồng ý lưu trên
điện thoại; rút lại ở Cài đặt → Điều khoản sử dụng. Web và app dùng cùng số phiên bản; đổi số thì mọi
người phải đồng ý lại.

## Điều khoản trong một phút

1. **Nguyên mẫu học sinh**, không phải sản phẩm thương mại hay thiết bị y tế; chưa thử trên trẻ thật.
2. **Không thay thế người lớn trông trẻ.** Có thể bỏ sót (che khuất, tối, ra khỏi khung) và báo nhầm.
   Xám = không nhìn rõ, không phải an toàn. Khẩn cấp: xử lý trực tiếp, gọi 115.
3. **Camera chỉ bật khi bấm**, tắt khi đổi tab. Xử lý trên máy; không ghi video; không gửi hình.
4. **Không nhận dạng danh tính.** Chỉ đoán trẻ/người lớn từ tỉ lệ cơ thể trong khung, không lưu.
5. **Số liệu phiên** (giờ, mức, khoảng cách, tên vật, mã số tạm thời; không ảnh) nằm trong bộ nhớ, chỉ
   thành tệp khi người dùng bấm tải.
6. **Điện thoại chỉ nhận chữ** (mức, lý do, giờ) qua dịch vụ trung gian Render và dịch vụ thông báo của
   trình duyệt. App Android gửi sự kiện mã hóa AES-256-GCM; máy chủ chuyển tiếp không có khóa.
7. **Chỉ quay người đã đồng ý;** trẻ em cần cha mẹ/người giám hộ đồng ý. Nhóm không thu dữ liệu trẻ em.
8. **Thử nghiệm:** đạo cụ mềm, đầu tù, quá lớn để nuốt; không đưa vào miệng; không dùng dao, kéo thật.
9. **Thành phần bên thứ ba** theo giấy phép riêng (bảng dưới); nhóm không phân phối lại dữ liệu.
10. **Quyền người dùng:** không đồng ý thì không bật camera; rút lại đồng ý; xóa số liệu; tắt thông báo.

## Dữ liệu đi đâu

| Dữ liệu | Ở đâu | Rời máy không |
|---|---|---|
| Hình camera | Bộ nhớ máy chạy ChildSafe, xử lý xong bỏ | Không |
| Video | Không ghi | Không |
| Ảnh kiểm tra | Chỉ khi bấm "Tải ảnh kiểm tra", lưu vào máy người dùng | Không |
| Số liệu phiên | Bộ nhớ; tệp CSV/JSON khi bấm tải | Không |
| Cảnh báo dạng chữ | Render (trong bộ nhớ, vài cảnh báo gần nhất) → dịch vụ push của trình duyệt → điện thoại | Có, chỉ chữ |
| Đăng ký nhận thông báo | Render + bản sao `outputs/phone_alerts/` trên laptop (git bỏ qua) | Có |
| Sự kiện app Android | Máy chủ chuyển tiếp, đã mã hóa, có hạn | Có, đã mã hóa |
| Đồng ý điều khoản | localStorage của trình duyệt | Không |

Video thử nghiệm đánh giá (nếu có): chỉ người lớn tình nguyện có đồng ý bằng văn bản (mục đích, thời gian
giữ, quyền rút lui), không commit, xóa sau dự án (`docs/ethics.md`).

## Quyền sử dụng mô hình và dữ liệu

| Thành phần | Giấy phép | Điều cần nói |
|---|---|---|
| Ultralytics YOLO11 | AGPL-3.0 | Dùng học tập được. Nếu công bố phần mềm cho người khác dùng (kể cả qua mạng) thì phải công bố mã nguồn theo AGPL, hoặc mua giấy phép Enterprise của Ultralytics. |
| MediaPipe | Apache 2.0 (thư viện) | Dùng tự do, giữ thông báo bản quyền. Điều kiện của từng tệp mô hình `.task` xem model card [chưa kiểm tra]. |
| timm / PyTorch | Apache 2.0 / BSD | Thư viện mở. Trọng số pretrained ImageNet có thể kèm điều kiện riêng [chưa kiểm tra]. |
| ChildSUn (Kaggle) | Kaggle ghi "unknown" | Điểm yếu nhất. Nhóm chỉ dùng cho nghiên cứu phi thương mại, trích dẫn bài báo gốc, không phân phối lại ảnh. Muốn dùng rộng hơn phải hỏi tác giả. |
| Open Images V7 | Nhãn CC BY 4.0; ảnh: giấy phép ghi kèm từng ảnh | Giữ tác giả/giấy phép/URL trong manifest. |
| Video Pexels (thử công khai) | Pexels License | Ghi nguồn trong `sources.json`. |

Repo dự án chưa có tệp LICENSE (mặc định: tác giả giữ mọi quyền). Nếu công khai mã nguồn, giấy phép
phải tương thích AGPL-3.0 vì có YOLO.

## Câu hỏi hội đồng có thể hỏi

- **Hình ảnh của bé có bị gửi lên mạng không?** Không. Xử lý trên máy; điện thoại chỉ nhận một dòng chữ.
- **Có lưu video không?** Không. Ảnh kiểm tra chỉ có khi người dùng tự bấm tải.
- **Có nhận ra mặt ai không?** Không nhận dạng danh tính; chỉ tìm vị trí mặt/miệng và đoán trẻ/người lớn
  để không báo khi người lớn cầm dao. Mã số người là tạm thời, đổi khi người ra khỏi khung.
- **Ai đồng ý cho việc quay?** Người dùng đồng ý điều khoản trước khi bật camera, và cam kết chỉ quay người
  đã đồng ý; trẻ em cần cha mẹ/người giám hộ. Thử nghiệm của nhóm chỉ có hai tác giả và đạo cụ.
- **Dữ liệu huấn luyện có hợp pháp không?** ChildSUn là bộ công khai trên Kaggle, giấy phép ghi "unknown":
  nhóm dùng cho nghiên cứu, trích dẫn, không phân phối lại. Open Images có giấy phép CC.
- **Có bán được không?** Chưa. Cần giấy phép YOLO phù hợp, xác nhận quyền dùng ChildSUn (hoặc tự thu dữ
  liệu), thử trên trẻ có phê duyệt đạo đức, và tuân thủ luật bảo vệ dữ liệu cá nhân.
- **Luật nào áp dụng?** Từ 01/01/2026: Luật Bảo vệ dữ liệu cá nhân 91/2025/QH15 và Nghị định 356/2025/NĐ-CP
  [chưa đối chiếu văn bản gốc]. Dữ liệu trẻ em cần đồng ý của người đại diện hợp pháp (và của trẻ từ 7 tuổi
  cho một số trường hợp) [chỉ từ tóm tắt thứ cấp].
- **Nếu hệ thống bỏ sót và bé gặp nguy?** Điều khoản ghi rõ ChildSafe không thay thế người lớn trông trẻ;
  lỗi nguy hiểm nhất là bỏ sót, nên màu xám báo "không nhìn rõ" thay vì "bình thường".

## Chưa làm / chưa chắc

- Màn hình đồng ý của app Android mới chạy trong test giả lập (Robolectric), chưa xem trên điện thoại thật.
- Hai mục luật ở trên chưa đối chiếu văn bản gốc; giấy phép từng tệp mô hình MediaPipe và trọng số pretrained chưa kiểm tra.
- Điều khoản do học sinh soạn cho dự án, chưa được người có chuyên môn pháp lý xem.
