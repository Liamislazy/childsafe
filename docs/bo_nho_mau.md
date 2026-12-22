# Bộ nhớ mẫu: dạy app nhận vật mới bằng ảnh, không cần huấn luyện lại

App so vật trước camera với các ảnh mẫu đã xem. Vật càng giống ảnh mẫu thì câu trả lời của bộ nhớ càng nặng ký; vật lạ thì vẫn theo mô hình gốc.

## Cách làm

1. Tạo thư mục `data/memory_photos`, trong đó mỗi loại vật một thư mục con: `knife`, `fork`, `spoon`, `scissors`, `fruit`, `coin`, `pen`... Vật nào mô hình đã có tên thì dùng đúng tên tiếng Anh đó.
2. Chụp mỗi loại **20 ảnh**, ít nhất 10. Vật chiếm gần hết ảnh. Đổi nền, góc và ánh sáng. Nên chụp bằng chính webcam sẽ dùng, và có vài ảnh vật đang được người lớn cầm.
3. Chạy lệnh dưới đây. Loại có dưới 5 ảnh sẽ bị bỏ qua.

```powershell
.venv\Scripts\python scripts\build_memory.py
```

4. Mở lại app. Để tắt bộ nhớ, đặt `object_memory.file: ''` trong `configs/default.yaml`.

Vật nguy hiểm chưa có trong luật của dự án thì phải khai thêm, ví dụ `--danger key button`.

## Cần nhớ

- **Nên có ảnh đồ ăn** (thư mục `fruit`). Khi bộ nhớ chưa có đồ ăn, app giữ nguyên câu trả lời "trái cây" của mô hình gốc nếu mô hình chắc từ 80%.
- Vật không có trong bộ nhớ dễ bị gọi nhầm thành vật có trong bộ nhớ. Vật nào sẽ đem ra demo thì nên có ảnh mẫu.
- App coi `toothbrush` là `pen`, vì YOLO hay nhận nhầm bút thành bàn chải. Bộ nhớ theo cùng quy ước.
- Bộ nhớ chỉ giúp **gọi đúng tên** vật mà YOLO đã tìm thấy. Vật YOLO không thấy thì bộ nhớ không giúp được.
- File `outputs/memory/memory.npz` chỉ chứa dãy số đặc trưng, không chứa ảnh. Không dùng ảnh trẻ em.
- Đổi mô hình phân loại thì phải dựng lại bộ nhớ. Nếu quên, app báo ra và chạy không có bộ nhớ.
- Khi báo cáo số đo, hãy thử trên những vật **không** có trong ảnh mẫu, và nói rõ điều đó.

Bộ nhớ khởi đầu trên máy này dựng từ ảnh Open Images (giấy phép CC BY, tên tác giả nằm trong `labels.csv`) bằng lệnh `scripts/build_memory.py --photos data/external/openimages/lowspec`. Nên thay bằng ảnh của nhóm.

Kết quả đo và cách đo: mục "Bộ nhớ mẫu" trong `docs/visef/kien_truc.md`.
