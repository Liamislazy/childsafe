# Tên vật: từ 80 tên lên 693 tên

YOLO chỉ biết 80 tên (bộ COCO). Vật nào nằm ngoài 80 tên đó thì YOLO gọi bằng tên gần giống nhất, hoặc không thấy. Từ 24/12/2026, app có thêm một danh sách tên riêng và một mạng nhỏ học các tên đó.

## Danh sách tên

- [`configs/ten_vat.txt`](../configs/ten_vat.txt): 693 tên, mỗi dòng `tên tiếng Anh = tên tiếng Việt`, chia 13 nhóm (nhỏ dễ hóc, sắc nhọn, đồ ăn, đồ chơi...). Màn hình hiện tên tiếng Việt.
- [`configs/ten_vat_khop.txt`](../configs/ten_vat_khop.txt): tên trong ba bộ ảnh COCO, LVIS và Open Images ứng với tên nào của mình. Dòng bắt đầu bằng `=` là các tên mà phụ huynh coi như một (cốc và ca).

**506 trong 693 tên có ảnh để học.** 187 tên còn lại (pin cúc áo, viên thuốc, bi, ốc vít, núm vú giả...) chưa có ảnh nào trong ba bộ ảnh trên, nên app **không bao giờ** nói ra các tên đó. Chúng nằm sẵn trong danh sách để chờ ảnh.

## App đọc tên thế nào

1. YOLO tìm khung của vật như trước.
2. Các vật gần tay hoặc gần miệng (nhiều nhất 6) được mạng phân loại xem lại, như trước. Mạng này nay có thêm **một nhánh đọc tên**: phần đầu của mạng dùng chung, các khối cuối chép ra một bản riêng rồi dạy 506 tên. Phần quyết định "nguy hiểm hay không" giữ nguyên từng con số.
3. Điểm của nhánh được cộng với tên YOLO gọi (YOLO càng chắc thì càng nặng), rồi lấy trung bình trong khoảng một giây để tên không nhảy.
4. Tên nào đạt từ 50% thì hiện. Không đạt thì hiện tên của YOLO bằng tiếng Việt.

Code: `vision/name_branch.py`, `vision/many_names.py`. Mỗi file `names.pt` chỉ dùng được với đúng mạng `best.pt` nằm cạnh nó; không khớp thì app báo và chạy như cũ.

## Tên mới đổi mức cảnh báo khi nào

Luật cảnh báo vẫn dựa trên tên của YOLO. Tên mới chỉ đổi mức trong hai trường hợp, và phải đạt từ 80%:

| Trường hợp | Trước | Nay |
|---|---|---|
| Đồ ăn mềm mà YOLO không có tên (bánh mì, mì, phô mai, bánh quy...) | NGUY HIỂM | CHÚ Ý, không gửi điện thoại, giống đồ ăn YOLO biết |
| Vật nhỏ, sắc hoặc độc bị YOLO gọi là cốc, muỗng, thú bông... | Không báo hoặc chỉ nhắc | NGUY HIỂM |

Bốn điều giữ an toàn:

- **Đồ ăn nhỏ, tròn hoặc cứng** (nho, nhãn, đậu phộng, kẹo, bắp rang...) vẫn báo NGUY HIỂM vì trẻ hay hóc. Danh sách ở `many_names.hard_food`.
- **Vật nhỏ hơn 0,35 bề ngang mặt** (khoảng 4 cm với trẻ nhỏ) không bao giờ thành đồ ăn nhờ tên mới. Lý do: đậu phộng, nhãn, hạt khô chưa có ảnh học, mạng có thể gọi nhầm chúng là một món mềm. Con số này chưa được dò, chỉ lấy lớn hơn một chút so với ống thử vật nhỏ 3,2 cm.
- Dao, kéo, nĩa, bút không bao giờ thành đồ ăn.
- Vật mà mạng phân loại đã coi là nguy hiểm cũng không thành đồ ăn.

## Đã đo gì (24/12/2026)

**Đọc tên.** Chấm một lần trên phần ảnh để riêng: 2.233 vật, 120 tên, 1.441 ảnh. Không ảnh nào và không người chụp nào trùng với ảnh học. "Gần đúng" là tên đồng nghĩa hoặc cùng loại, ví dụ chai và chai bia, bánh mì và bánh kẹp.

| | YOLO một mình | YOLO cộng nhánh đọc tên |
|---|---|---|
| Máy có GPU: đúng tên | 29,5% | **61,9%** |
| Máy có GPU: đúng hoặc gần đúng | 42,5% | **78,2%** |
| Máy nhẹ: đúng tên | 22,8% | **51,7%** |
| Máy nhẹ: đúng hoặc gần đúng | 34,6% | **67,8%** |

- Với tên app thật sự hiện ra (từ 50%): máy có GPU đúng 70%, đúng hoặc gần đúng 85%. Máy nhẹ: 66% và 82%. Nghĩa là **cứ khoảng sáu tên hiện ra vẫn có một tên sai hẳn**.
- Vật nguy hiểm bị gọi là đồ ăn: 2 trong 389, ở cả hai máy. Đồ ăn mềm được nhận là đồ ăn: 88% (GPU) và 78% (máy nhẹ).
- YOLO thấp một phần vì nó không có tên để gọi: chỉ biết 80 tên. Phép đo này cắt vật theo khung có sẵn, nên không tính việc YOLO không thấy vật.
- Trên phần ảnh phát triển (2.065 vật, 239 tên) máy có GPU đúng tên 64,9%, máy nhẹ 52,5%.

**Cả app trên 320 ảnh đứng yên.** Thêm tên không làm đổi mức cảnh báo của ảnh nào. Tên hiện ra ở vật sát miệng đúng hoặc gần đúng 38 trong 53 lần.

**Thời gian.** Đọc thêm tên tốn khoảng 6 ms mỗi khung (RTX 3050). Khởi động cùng lúc đó nhanh hơn trước: phần nạp mô hình từ 92 giây còn 40 giây, vì bỏ bước đóng băng mạng (`torch.jit.freeze`) vốn tốn 40 giây mà không làm chạy nhanh hơn.

**Mạng nhẹ học từ mạng lớn.** Cho mạng lớn làm thầy của mạng nhẹ (`train_names.py --teacher`) nâng máy nhẹ từ 51,2% lên 52,5% trên phần phát triển. Mức tăng nhỏ.

**Đã thử nhưng để tắt:** thêm bộ tìm vật YOLOE biết sẵn 693 tên (`detector.open_names`). Nó giúp báo thêm một ít vật, nhưng hay gọi môi là "son môi", tăng báo nhầm và tốn thêm khoảng 70 ms mỗi khung.

Chưa đo: webcam thật, và 187 tên chưa có ảnh.

## Muốn thêm ảnh cho 187 tên còn thiếu

Đoán tên chưa có ảnh bằng nghĩa của từ (học cách suy từ tên này sang tên kia) đã thử và **không dùng**: giấu ảnh của khoảng một phần tư số tên rồi bắt mạng đoán, thì trong những lần mạng dám nói tên bị giấu, chỉ khoảng 30 đến 40% đúng.

Nguồn ảnh hợp nhất tìm được (24/12/2026, mới tra danh sách, chưa tải):

- **[V3Det](https://huggingface.co/datasets/myownskyW7/V3Det)** ([bài báo](https://arxiv.org/abs/2304.03752)): khoảng 13.200 loại vật, có khung. 53 trong 168 tên đã dò có đúng tên trong đó: viên thuốc, đinh, vít, đai ốc, ghim bấm, dao cạo, que diêm, sơn móng tay, đậu phộng, nhãn, chôm chôm, măng cụt, bình sữa, cốc tập uống... Chưa biết mỗi loại có bao nhiêu ảnh. Tải được từng ảnh theo địa chỉ, nên chỉ cần lấy ảnh của các tên thiếu. Nhãn theo CC BY 4.0, còn ảnh là của người chụp trên Flickr và phải theo điều khoản của Flickr.
- Không có trong V3Det: **pin cúc áo, viên bi, núm vú giả, hạt nở**. Nhóm này nên tự chụp đồ vật (không cần có người trong ảnh).
- Roboflow Universe có vài bộ nhỏ về pin và đồng xu, chất lượng nhãn chưa kiểm.
