# Kiến trúc nhận dạng vật: nhiều mô hình, nhiều góc nhìn, có giới hạn bỏ sót

Bản kỹ thuật ngày 22/12/2026. Mọi số ở đây tạo lại được bằng `scripts/evaluate_fusion.py`.

## Câu hỏi

Bài gần nhất, Ramadan và cộng sự (2025, doi 10.21070/ijins.v26i4.1851), dùng YOLOv11n và khoảng cách tay–miệng. Phần tóm tắt báo đúng 92% khi không có vật và 74% khi có vật. Nhóm mới đọc phần tóm tắt, chưa đọc toàn văn. Dự án nhắm vào đúng trường hợp có vật.

## Sơ đồ

```mermaid
flowchart LR
  A[Camera A] --> D[YOLO tìm người và vật]
  A --> L[MediaPipe: mặt, tay, miệng]
  B[Camera B] --> G[Hình học 3D: khoảng cách miệng–vật]
  L --> G
  D --> C[Ảnh cắt quanh vật]
  C --> E1[EfficientNet-B0]
  C --> E2[MobileNetV3]
  C --> E3[VGG19-BN]
  E1 & E2 & E3 --> F[Hợp nhất xác suất đã hiệu chuẩn]
  F --> V[Hợp nhất nhiều góc nhìn của cùng một vật]
  V --> Q{Ngưỡng có giới hạn bỏ sót, tính theo từng vật}
  Q -->|chắc chắn an toàn| S[Không báo]
  Q -->|còn lại| R[Luật rủi ro theo thời gian]
  G -->|chắc chắn xa| R
  R --> O[Ba mức cảnh báo]
```

Đã có trong app: YOLO, MediaPipe, luật rủi ro. Hai camera mới thử bằng mô phỏng. Phần hợp nhất và ngưỡng mới chạy trên dữ liệu đã lưu, **chưa nối vào app**.

## Kết quả bỏ từng thành phần

Cách chia theo ảnh gốc `42e3fb2547c5`. Tổ hợp được chọn chỉ bằng tập val. Khoảng tin cậy 95% lấy mẫu lại theo ảnh gốc.

| Hệ thống | Test | Khoảng tin cậy | Val |
|---|---|---|---|
| Một mạng (EfficientNet-B0) | 92,0% | 88,6–95,2 | 87,3% |
| + hợp nhất 3 mạng | 93,5% | 89,9–96,3 | 90,0% |
| + nhiều góc nhìn mỗi vật | **96,0%** (193/201 vật) | 93,0–98,5 | 91,7% (189/206 vật) |

Cách đọc cho đúng:

- **Đơn vị đếm khác nhau.** Hai dòng đầu đếm ảnh, dòng cuối đếm vật.
- **"Nhiều góc nhìn" ở đây là 5 bản biến đổi có sẵn của một ảnh**, không phải khung hình camera thật.
- **Tập test dễ hơn tập val.** Gộp cả hai được 382/407 vật (93,9%). Nếu chỉ nêu 96,0% thì phải nêu kèm số này.
- **Đánh đổi:** tỉ lệ nhận ra vật nguy hiểm trên test giảm từ 98,2% xuống 97,1% khi hợp nhất, 97,4% khi thêm nhiều góc nhìn.
- **Chi phí:** bản hợp nhất mất khoảng 164 ms mỗi ảnh cắt trên RTX 3050, chủ yếu vì VGG19 có 139,6 triệu tham số. Chưa dùng trực tiếp được.

## Ý mới: giới hạn bỏ sót tính theo vật, không theo ảnh

Các ảnh sao chép từ một ảnh gốc không độc lập. Hiệu chuẩn thông thường đếm từng ảnh nên tưởng mình có nhiều dữ liệu hơn thực tế. Thử 1.500 lần chia ngẫu nhiên 155 vật nguy hiểm (val và test), mục tiêu bỏ sót tối đa 5%:

| Số vật dùng để hiệu chuẩn | Đếm theo ảnh | Đếm theo vật |
|---|---|---|
| 30 | 5,7% (vượt) | 3,0% |
| 60 | 5,6% (vượt) | 4,1% |
| 100 | 5,3% (vượt) | 4,4% |

Bảng này dùng tổ hợp EfficientNet, EfficientNet bền nhiễu và VGG19. Mức vượt nhỏ nhưng lặp lại ở cả ba cỡ mẫu.

Có thêm một ngưỡng chặt hơn: chắc 90% rằng tối đa 5% số vật nguy hiểm bị bỏ sót ở bất kỳ góc nhìn nào. Hiệu chuẩn trên val rồi đo trên test: không bỏ sót góc nhìn nào của 76 vật nguy hiểm, đổi lại chỉ 76,8% ảnh an toàn được cho qua ngay.

**Giới hạn:** lời hứa chỉ đúng với vật mới lấy từ cùng nguồn với dữ liệu hiệu chuẩn. Webcam là nguồn khác nên phải hiệu chuẩn lại bằng dữ liệu nhóm tự quay. Tập val cũng đã dùng để chọn thời điểm dừng huấn luyện, nên chưa hoàn toàn độc lập.

## Báo sớm: dự đoán vật sắp tới miệng

**Câu hỏi:** có thể báo trước khi vật chạm miệng, thay vì đợi vật đã ở gần, mà không báo nhầm khi người đó gãi tai hay vuốt tóc không?

**Cách làm** (`src/childsafe/vision/intent.py`):

1. Chạy song song 47 bộ lọc Kalman, mỗi bộ là một cách giải thích: tay nghỉ, tay cử động tự do, hoặc tay đang đi tới một đích với thời gian còn lại nhất định.
2. Có 5 đích: miệng, hai bên mặt, tóc, ngực. Bốn đích sau là "đích giả" để tranh lời giải thích với miệng.
3. Đường đi của tay theo mô hình giật tối thiểu (minimum jerk) của cử động tay người.
4. Sau mỗi khung hình, quy tắc Bayes chia lại xác suất cho 47 cách giải thích. Tổng xác suất của "tới miệng trong vòng h giây" là điểm báo sớm.
5. Tám tham số được tìm bằng thuật toán bầy sói xám (Grey Wolf Optimizer), so với bầy đàn hạt (PSO) và tìm ngẫu nhiên, mỗi cách 200 lượt thử, chạy lại 3 lần.

**Kết quả trên chuyển động mô phỏng**, kiểu tốc độ chưa từng dùng để tinh chỉnh, 700 lần đưa tay lên miệng và 700 cử động gây nhầm:

| Cách báo | Báo trước trung bình | Báo trước ít nhất 0,2 giây | Báo nhầm |
|---|---|---|---|
| Khoảng cách chia tốc độ, đã tinh chỉnh | 0,011 giây | 0% | 3,6% |
| Bộ lọc, tham số đoán ban đầu | 0,058 giây | 6% | 2,7% |
| Bộ lọc, tham số do bầy sói tìm | 0,099 giây [0,092–0,107] | 17% | 5,4% |
| Bộ lọc + bầy sói, cho báo nhầm nhiều hơn | 0,214 giây | 49% | 28,1% |

**Phát hiện: tinh chỉnh có thể học tủ mô phỏng.** Lần đầu chỉ tinh chỉnh trên một kiểu chuyển động. Trên đúng kiểu đó, bầy sói tăng thời gian báo trước từ 0,049 lên 0,097 giây. Trên kiểu khác, nó giảm từ 0,074 xuống 0,032 giây, kém cả tham số đoán. Trộn nhiều kiểu tốc độ, mức nhiễu và tốc độ khung hình thì lỗi này hết. Đây là cùng một bài học với rò rỉ dữ liệu ảnh.

**Bầy sói không hơn hẳn các cách khác.** Điểm tinh chỉnh (trung vị 3 lần): bầy sói 0,056, PSO 0,053, ngẫu nhiên 0,050 giây. Trên chuyển động mới, trung bình ba lần lần lượt là 0,101, 0,108 và 0,094 giây. Phần lớn mức tăng đến từ bộ lọc và cách tinh chỉnh, không phải từ tên thuật toán. Giới nghiên cứu cũng phê bình bầy sói gần giống PSO và thiên về nghiệm ở gốc tọa độ, nên nhóm luôn chạy kèm hai cách kia.

**Giới hạn:**

- Tất cả số trên là mô phỏng. Chưa có số nào trên người thật.
- Trên video webcam 24 giây hiện có, chỉ 17 trong 394 dòng người–khung hình thấy cả mặt lẫn tay, nên chưa đánh giá được. Bộ dự đoán vì thế chưa nối vào app.
- Tay phải tới khá gần mặt mới phân biệt được miệng với tai. Muốn báo sớm hơn phải thêm manh mối. Một hướng là độ há miệng: ở người lớn tự ăn, độ há miệng đạt một nửa mức lớn nhất ở khoảng 57% thời gian cử động (Quinlan và Culham, 2015).

Chạy lại: `python scripts/tune_intent.py --method wolf --seeds 0 1 2` (và `swarm`, `random`), rồi `python scripts/evaluate_intent.py`.

## Bộ nhớ mẫu: nhận vật theo ảnh mẫu, không huấn luyện lại

**Câu hỏi:** mô hình trong app đúng 87,8% trên ChildSUn. Trên ảnh thật ngoài đời thì sao, và có cách nào cải thiện mà không phải huấn luyện lại không?

**Lỗi tìm được khi đo:** app cắt đúng khung của vật, rồi bước tiền xử lý chỉ giữ ô vuông ở giữa. Dao, nĩa, thìa trong bộ ảnh thử thường dài gấp khoảng 2,6 lần bề ngang, nên mô hình chỉ thấy khúc giữa. Đã sửa: đệm khung thành hình vuông để thấy trọn vật (`square_crop`). Ảnh ChildSUn vốn vuông nên các số trên ChildSUn không đổi.

**Cách làm bộ nhớ** (`src/childsafe/classifier/memory.py`):

1. Mạng biến mỗi ảnh mẫu thành một dãy số đặc trưng và cất vào bộ nhớ.
2. Vật mới được so với mọi ảnh mẫu. Ảnh càng giống thì phiếu càng nặng, mỗi loại vật có tổng phiếu ngang nhau dù nhiều hay ít ảnh.
3. Trộn hai câu trả lời: `p = (1 − w) · p_mạng + w · p_bộ_nhớ`. Vật càng giống ảnh mẫu thì `w` càng lớn.
4. Nếu mạng chắc từ 80% đó là đồ ăn mà bộ nhớ chưa có ảnh đồ ăn, giữ câu trả lời của mạng.

**Kết quả trên ảnh Open Images**: 388 vật, 229 người chụp. Năm thông số chọn trên một nửa số người chụp, chấm trên 195 vật của nửa còn lại. MobileNetV3-Large, mô hình app đang dùng:

| | Đúng tên (dao, nĩa, thìa) | Đúng tên (cả 7 loại) | Dao, nĩa, kéo được gọi là nguy hiểm | Chắc chắn mà sai |
|---|---|---|---|---|
| App trước đây | 27,2% | 12,8% | 16,1% | 13,8% |
| Sửa cách cắt | 45,7% | 21,5% | 51,6% | 24,1% |
| Sửa cách cắt + 5 ảnh mẫu mỗi loại | 51,3% | 31,8% | 43,9% | 10,9% |
| Sửa cách cắt + 20 ảnh mẫu mỗi loại | **55,0%** | **43,6%** | 42,7% | **7,2%** |

Riêng phần bộ nhớ thêm vào (khoảng 95%, tính theo người chụp): đúng tên 3 loại +9,3 điểm [+3,1; +17,3]; chắc chắn mà sai −16,9 điểm [−22,8; −11,1]; dao, nĩa, kéo được gọi là nguy hiểm −8,9 điểm [−18,2; 0,0].

**Đọc kết quả cho đúng:**

- Bộ nhớ có cái giá: mô hình bớt chắc chắn hơn, nên ít vật sắc được gọi thẳng là "nguy hiểm" hơn. Phần giảm chuyển sang "chưa chắc". Tỉ lệ gọi vật sắc là "an toàn" gần như không đổi (4,8% và 4,4%).
- Cột "cả 7 loại" thấp ở hai dòng đầu vì mạng gốc không có tên cho chai, điện thoại và bàn chải.
- 55% vẫn thấp. Đây là ảnh khó, khác hẳn ChildSUn, và **chưa phải số đo trên webcam**.
- Nửa chấm điểm đã được xem ba lần, vì phần bảo vệ đồ ăn được thêm rồi sửa sau lần đầu. Bản đầu tiên, chưa có phần này, đạt 60,3%. Bản cuối vẫn dùng thông số chọn từ nửa kia, không chọn theo điểm chấm.
- Chưa đo ảnh hưởng với trái cây, bóng, đồ chơi vì máy này không có ảnh.

Tạo lại số: `python scripts/evaluate_memory.py`. Cách dạy vật mới: `docs/bo_nho_mau.md`.

## So YOLO26 với YOLO11

Theo số của hãng trên COCO, YOLO26 tốt hơn YOLO11. Nhóm đo lại trên đúng loại vật của dự án (240 ảnh Open Images; ở ba dòng sau, vật được thu nhỏ còn 40, 60, 90 px trong khung 1280×720; chưa dùng lượt phóng to của app):

| Bản s, đúng tên và đúng chỗ | YOLO11s | YOLO26s | Chênh (khoảng 95%) |
|---|---|---|---|
| Ảnh gốc (388 vật) | 63,7% | 63,1% | −0,5 [−4,4; +3,5] |
| Vật 40 px | 2,9% | 5,0% | +2,1 [−0,8; +5,2] |
| Vật 60 px | 18,3% | 18,3% | 0,0 [−4,6; +5,0] |
| Vật 90 px | 37,1% | 35,4% | −1,7 [−6,7; +3,4] |

| Bản n (máy yếu), đúng tên và đúng chỗ | YOLO11n | YOLO26n | Chênh (khoảng 95%) |
|---|---|---|---|
| Ảnh gốc (388 vật) | 45,1% | 50,0% | +4,9 [0,0; +10,3] |
| Vật 40 px | 0,0% | 0,4% | +0,4 [0,0; +1,3] |
| Vật 60 px | 2,1% | 2,9% | +0,8 [0,0; +2,1] |
| Vật 90 px | 10,4% | 13,8% | +3,3 [−1,2; +7,8] |

**Kết luận:** bản s không tốt hơn nên app giữ YOLO11s. Bản n có vẻ nhỉnh hơn, nhưng khoảng sai số còn chạm 0. Tốc độ CPU đo xen kẽ trên cùng máy gần như bằng nhau (trung vị 254 và 239 ms, lúc máy đang bận). Chưa đổi model cho máy yếu, và chưa thử YOLO26n trên GPU Intel.

Điều đáng chú ý hơn: vật từ 60 px trở xuống thì cả bốn bản đều không tìm đúng được hơn 80% số vật (không tính lượt phóng to). Lượt phóng to quanh tay và miệng trong app, webcam rõ hơn và ngồi gần hơn quan trọng hơn việc đổi đời YOLO.

## Học thêm ảnh đời thường và hỏi ý kiến thứ hai (23/12/2026)

**Câu hỏi:** mạng chỉ học ChildSUn gọi đúng "nguy hiểm" cho 42,7% dao, nĩa, kéo trong ảnh Open Images. Vì sao thấp, và làm sao để cao hơn mà không báo nhầm nhiều hơn?

**Ba nguyên nhân tìm được:**

1. Ảnh ChildSUn chụp một vật, nền trơn. Ảnh thật có tay, bàn, vật chồng nhau. Mạng cũ chưa thấy những thứ này lần nào và cũng không có tên "khác".
2. Luật cũ đòi một **tên** phải chắc từ 70%. Khi mạng phân vân "dao 45%, nĩa 45%", cả hai đều nguy hiểm nhưng app lại trả lời "chưa chắc".
3. App bỏ mọi khung YOLO dưới 35%, dù nhiều khung trong đó là dao thật.

**Dữ liệu** (`scripts/build_everyday_set.py`): 51.800 vật cắt từ Open Images và COCO, trong đó 44.331 để học. Bỏ mọi ảnh gắn nhãn Boy hoặc Girl và mọi ảnh COCO có lời tả nhắc tới trẻ em. Bài nháp dùng 2.157 vật để chọn mô hình và ngưỡng. Ba phần để dành chỉ chấm một lần ở cuối: 195 vật đã dùng ở mục Bộ nhớ mẫu, 2.239 vật từ phần test của Open Images và 2.878 vật từ COCO val2017 (YOLO cũng chưa học phần này). Ảnh của cùng một người chụp trên Open Images không nằm ở cả hai phía.

**Cách làm:**

1. **Cắt có bối cảnh** (`in_context`): thay vì đệm xám quanh vật, giữ phần ảnh thật xung quanh và làm tối nó. Mạng thấy được bàn tay, cái đĩa mà vẫn biết vật nào đang được hỏi.
2. **Làm hỏng ảnh giống webcam** khi học: mờ, nhiễu, tối, lệch màu, ảnh nhỏ phóng to, khung lệch.
3. **Hàm mất mát có thêm phần "nguy hiểm hay không"**, tính trên tổng xác suất của các tên nguy hiểm, để nhầm dao với nĩa bị phạt ít hơn nhầm dao với thìa.
4. **Thầy dạy trò:** ConvNeXt-Small học trước, rồi dạy lại MobileNetV3-Large cho máy yếu.
5. **Luật theo nhóm:** app cộng xác suất của mọi tên nguy hiểm rồi mới so với ngưỡng 70%.
6. **Ý kiến thứ hai** (`vision/second_opinion.py`): khung YOLO yếu (từ 10%) mang tên dao, nĩa, kéo, bút, thìa được đưa cho mạng xem. Hồi quy logistic gộp hai điểm thành một xác suất. Mạng chỉ được nâng khung yếu lên, không được bác khung YOLO đã chắc.

**So sánh các cách huấn luyện, trên bài nháp** (386 vật sắc nhọn; khoảng dao động mỗi số khoảng ±4 điểm):

| Mạng | Ảnh cắt | Thầy dạy | Vật sắc nhọn được gọi là nguy hiểm | Vật vô hại bị gọi là nguy hiểm | ChildSUn, đúng tên (tập kiểm) |
|---|---|---|---|---|---|
| MobileNetV3-Large, 12 vòng | sát vật | không | 78,0% | 5,1% | 88,1% |
| MobileNetV3-Large, 24 vòng | sát vật | ViT-B | 81,4% | 3,9% | 88,1% |
| EfficientNet-B0, 24 vòng | sát vật | ViT-B | 80,8% | 3,9% | 88,2% |
| MobileNetV3-Large, 24 vòng | có bối cảnh | không | 77,7% | 3,3% | 87,1% |
| **MobileNetV3-Large, 24 vòng (máy yếu)** | có bối cảnh | ConvNeXt-S | 79,3% | 3,5% | 89,4% |
| ConvNeXt-B, 6 vòng | sát vật | không | 79,0% | 3,0% | 92,6% |
| ViT-B, 6 vòng | sát vật | không | 85,5% | 3,6% | 92,9% |
| **ConvNeXt-S, 5 vòng (máy có NVIDIA)** | có bối cảnh | không | **88,3%** | **2,7%** | **94,0%** |

- Với mạng nhỏ, các cách làm chỉ hơn kém nhau 1 đến 4 điểm, nằm trong khoảng dao động. Chưa thể nói bối cảnh hay thầy dạy giúp mạng nhỏ.
- Mạng lớn có bối cảnh hơn mạng nhỏ khoảng 9 điểm. Đây là lý do app dùng mạng lớn khi có card NVIDIA.

### Kết quả trên ảnh để dành, chấm đúng một lần

**1. Vật đã được khoanh sẵn.** Trong ngoặc là khoảng 95%, tính theo người chụp.

| Dao, nĩa, kéo được gọi là nguy hiểm | App trước 23/12 (có bộ nhớ mẫu) | MobileNetV3 mới (máy yếu) | ConvNeXt-S mới (có NVIDIA) |
|---|---|---|---|
| Phần cũ: 62 vật, đúng bộ ảnh của mục Bộ nhớ mẫu | 42,7% | 95,2% [88–100] | **95,2%** [90–100] |
| Open Images test: 338 vật | 45,6% [39–52] | 93,2% [90–96] | **96,2%** [93–98] |
| COCO val: 353 vật | 18,1% [14–23] | 81,3% [77–86] | **86,1%** [82–90] |

| Mặt còn lại | App trước 23/12 | MobileNetV3 mới | ConvNeXt-S mới |
|---|---|---|---|
| Vật vô hại bị gọi là nguy hiểm, Open Images test | 3,9% | 2,2% | 2,5% |
| Vật vô hại bị gọi là nguy hiểm, COCO | 5,9% | 3,0% | 2,3% |
| Vật sắc nhọn bị gọi là **vô hại**, Open Images test | 0,3% | 2,7% | 2,4% |
| Đúng tên (dao, nĩa, kéo, thìa), Open Images test | 55,3% | 88,8% | 91,7% |
| ChildSUn test, đúng tên | 87,8% (không bộ nhớ) | 91,8% | **96,2%** |
| ChildSUn test, vật nguy hiểm được gọi là nguy hiểm | 96,3% | 95,5% | 98,2% |

**2. Ảnh nguyên khung**, YOLO phải tự tìm vật. "Tìm thấy" là có khung mang nghĩa nguy hiểm đặt đúng chỗ. "Báo nhầm" là số khung nguy hiểm trên 100 ảnh COCO không có vật nguy hiểm.

| | Tìm thấy, Open Images test | Tìm thấy, COCO | Báo nhầm |
|---|---|---|---|
| Có NVIDIA, trước (YOLO11s) | 79,0% | 46,7% | 22,1 |
| Có NVIDIA, nay (YOLO11m + ConvNeXt-S) | **90,5%** | **68,8%** | **6,1** |
| Không có NVIDIA, trước (YOLO11n) | 64,2% | 28,9% | 13,9 |
| Không có NVIDIA, nay (YOLO11n + MobileNetV3) | **80,2%** | **45,9%** | **5,3** |

**Đọc kết quả cho đúng:**

- Đây là ảnh chụp trên mạng, **chưa phải số đo trên webcam**, và chưa phải số đo của cả chuỗi cảnh báo. Cảnh báo còn cần vật ở gần miệng, khuôn mặt nhìn rõ và nhiều khung liên tiếp.
- Mức tăng của mục 1 gộp cả mạng mới lẫn luật theo nhóm. Chỉ đổi luật mà giữ mạng cũ thì Open Images test lên 79,0%, nhưng vật vô hại bị gọi nhầm tăng lên 13,1%. Mạng mới mới là phần giữ được báo nhầm thấp.
- Có một cái giá: tỉ lệ vật sắc nhọn bị gọi là vô hại tăng từ 0,3% lên khoảng 2,5%. Mạng cũ ít nói "vô hại" vì nó thường trả lời "chưa chắc". YOLO vẫn giữ quyền báo riêng: mạng không được bác khung dao, kéo mà YOLO đã chắc.
- COCO khó hơn vì vật nhỏ và bị che nhiều. Vẫn còn khoảng 3 trong 10 vật sắc nhọn bị bỏ sót khi nhìn nguyên khung, chủ yếu là vật nhỏ.
- Ảnh COCO của bài nháp nằm trong dữ liệu YOLO đã học, nên trọng số của ý kiến thứ hai có thể hơi lạc quan. Các bảng điểm cuối không bị ảnh hưởng, vì YOLO chưa học những ảnh đó.
- 42,7% lấy từ lần đo ngày 22/12. Lần này không chấm lại cách cũ trên phần cũ, vì file bộ nhớ trong máy có chứa ảnh mẫu lấy từ chính phần đó.
- Bút trong COCO chỉ có 25 cái (YOLO không có tên "bút"), chưa đủ để kết luận.

**Bộ nhớ mẫu với mạng mới:** thử trên bài nháp thì kém đi (đúng tên 85,0% xuống 75,4%), nên app tắt bộ nhớ khi dùng mạng mới. Bộ nhớ có ích khi mạng chưa biết ảnh đời thường; khi mạng đã biết rồi thì vài chục ảnh mẫu chỉ làm nhiễu.

### Tốc độ

Đo trên laptop demo (RTX 3050, i5-13420H) lúc CPU bị giữ ở khoảng 64–68% tốc độ, ảnh 1280×720, một người, hạn chót 220 ms mỗi khung:

| Lượt 1 / lượt 2 | Trung vị | Phân vị 90 | Khung quá hạn |
|---|---|---|---|
| Trước: YOLO11s, mạng cũ | 132 / 145 ms | 228 / 231 ms | 13% / 16% |
| YOLO11s + ý kiến thứ hai (MobileNetV3) | 161 / 176 ms | 243 / 240 ms | 22% / 18% |
| YOLO11s + ý kiến thứ hai (ConvNeXt-S) | chỉ đo lượt 2: 179 ms | 255 ms | 24% |
| Nay: YOLO11m + ý kiến thứ hai (ConvNeXt-S) | 181 / 198 ms | 247 / 261 ms | 23% / 35% |

- Tìm được nhiều hơn thì phải trả bằng thời gian. Để bù lại, app dùng lại câu trả lời trong 0,3 giây nếu khung hầu như không dịch, bỏ qua ý kiến thứ hai khi không kịp giờ, và **tự đổi sang YOLO11s** khi hơn một phần ba của 60 khung gần nhất bị trễ.
- Hai lượt đo lệch nhau khá nhiều. Lúc máy bị hãm, YOLO11m nằm sát mức tự đổi, nên khi demo app có thể lùi về YOLO11s sau khoảng một phút. **Chưa đo lúc CPU chạy đủ tốc độ.**
- Khoảng 40 ms của bộ dò là thời gian CPU gửi lệnh sang GPU, không phải GPU tính. Vì vậy CPU bị hãm làm chậm cả phần chạy trên GPU. App in cảnh báo lúc khởi động nếu gặp chuyện này.

### Làm lại từ đầu

```powershell
.venv\Scripts\python scripts\build_everyday_set.py --labels --plan --download
.venv\Scripts\python scripts\pack_everyday_crops.py
.venv\Scripts\python scripts\train_everyday.py --context --arch convnext_small.in12k_ft_in1k --epochs 5 --lr 1e-4
.venv\Scripts\python scripts\evaluate_everyday.py --net large=outputs/everyday/live_gpu/best.pt
```

Lần tải đầu cần khoảng 4 GB cho riêng các file nhãn. Lệnh cuối chấm trên bài nháp. `--final` chấm phần để dành và chỉ chạy được một lần. Muốn dùng trên máy khác, chép `outputs/everyday/live/best.pt`, `outputs/everyday/live_gpu/best.pt` và `models/yolo11m-seg.pt` sang đúng chỗ cũ, vì các file này không nằm trên GitHub.

## Bước tiếp theo: tăng điểm bằng huấn luyện

1. Thêm mạng nền DINOv2 đã học sẵn từ lượng ảnh lớn.
2. Học tương phản có nhãn (SupCon): kéo các bản sao của cùng ảnh gốc và cùng loại vật lại gần nhau.
3. Đánh giá chéo 5 phần theo ảnh gốc, nhiều hạt giống. Đây mới là con số chính, thay cho một lần chia.
4. Chưng cất cả nhóm mạng vào MobileNetV3 để chạy được trên máy yếu.

Mốc phấn đấu là 94% ở đánh giá chéo. Nếu không đạt thì báo đúng số đo được.

## Tài liệu

- Han và cộng sự, 2021. Trusted Multi-View Classification. arXiv 2102.02051
- Dunn, Wasserman, Ramdas, 2018. Distribution-Free Prediction Sets for Two-Layer Hierarchical Models. arXiv 1809.07441
- Lee, Barber, Willett, 2023. Distribution-free inference with hierarchical data. arXiv 2306.06342
- Angelopoulos và cộng sự, 2022. Conformal Risk Control. arXiv 2208.02814
- Selective Conformal Risk Control, 2025. arXiv 2512.12844
- Oquab và cộng sự, 2023. DINOv2. arXiv 2304.07193
- Khosla và cộng sự, 2020. Supervised Contrastive Learning. arXiv 2004.11362
- Hinton và cộng sự, 2015. Distilling the Knowledge in a Neural Network. arXiv 1503.02531
- Ahmad và cộng sự, 2015. Bayesian Intent Prediction in Object Tracking Using Bridging Distributions. arXiv 1508.06115
- Blom và Bar-Shalom, 1988. The interacting multiple model algorithm. doi 10.1109/9.1299
- Flash và Hogan, 1985. The coordination of arm movements. doi 10.1523/jneurosci.05-07-01688.1985
- Mirjalili và cộng sự, 2014. Grey Wolf Optimizer. doi 10.1016/j.advengsoft.2013.12.007
- Niu và cộng sự, 2019. The defect of the Grey Wolf optimization algorithm. doi 10.1016/j.knosys.2019.01.018
- Camacho-Villalón và cộng sự, 2022. Exposing the grey wolf, moth-flame, whale, firefly, bat, and antlion algorithms. doi 10.1111/itor.13176
- Snell và cộng sự, 2017. Prototypical Networks for Few-shot Learning. arXiv 1703.05175
- Zhang và cộng sự, 2022. Tip-Adapter. doi 10.1007/978-3-031-19833-5_29
- Quinlan và Culham, 2015. Direct comparisons of hand and mouth kinematics during grasping, feeding and fork-feeding actions. doi 10.3389/fnhum.2015.00580

Đã kiểm tên bài và mã arXiv hoặc DOI (riêng bài Quinlan và Culham mới thấy trong kết quả tìm kiếm). Nội dung mới đọc qua kết quả tìm kiếm, nhóm cần đọc bản gốc trước khi trích dẫn.
