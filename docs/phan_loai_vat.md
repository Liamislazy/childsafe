# Vật nào ở miệng bé thì báo, vật nào thì không

Camera chỉ biết **tên vật**, không biết bên trong có gì hay vật có bị vỡ không. Bảng này nói mỗi tên dẫn tới mức nào khi vật ở sát miệng. Tên nào không có trong bảng thì vẫn báo **NGUY HIỂM**.

Danh sách nằm ở `object_harm` và `food` trong `configs/default.yaml`. Muốn đổi mức của một vật thì chuyển tên nó sang dòng khác rồi bật lại demo.

## Bảng phân loại (đủ 80 tên của YOLO)

| Mức khi ở miệng | Tên YOLO | Vì sao |
|---|---|---|
| **Không báo** | `cup` cốc, `bowl` tô | Làm ra để uống và ăn. Bé dùng nhiều lần mỗi ngày. |
| **Không báo** | `tie` cà vạt, khăn đeo cổ | Đeo sẵn ở cổ nên lúc nào cũng gần miệng. |
| **Không báo nếu to** (cạnh dài từ 2,5 lần bề ngang mặt) | Bàn, ghế, giường, tivi, tủ lạnh, balô, xe, con vật... | Đồ thật quá to để đưa vào miệng, chỉ đứng cạnh hoặc sau mặt bé. Nếu nhỏ thì là đồ chơi, vẫn báo NGUY HIỂM. |
| **CHÚ Ý trên màn hình, không gửi điện thoại** | 10 tên đồ ăn (`banana`, `apple`...) | Bé đang ăn, nhưng đồ ăn vẫn có thể gây hóc [1]. |
| | `spoon` muỗng | Bé đang ăn. Không im hẳn vì YOLO đôi khi gọi nĩa là muỗng (xem phần đo). |
| | `bottle` chai | Bé đang uống, nhưng camera không biết trong chai là gì. Đã có bé 17 tháng uống nhầm xăng đựng trong chai nước giải khát [2]. |
| | `teddy bear` thú bông | To và mềm, nhưng mắt và cúc có thể rơi ra. |
| | `book` sách | Bé có thể xé và nuốt giấy. |
| **NGUY HIỂM** | `wine glass` ly thủy tinh | Chất liệu thủy tinh dễ vỡ gây nguy hiểm (nâng từ CHÚ Ý lên NGUY HIỂM ngày 31/12/2026 theo tham vấn chuyên môn Nhi khoa [5]). |
| **NGUY HIỂM**, cầm trên tay cũng báo | `knife` dao, `scissors` kéo | Sắc. |
| **NGUY HIỂM**, cầm trên tay thì CHÚ Ý | `fork` nĩa | Nhọn. |
| **NGUY HIỂM** | `toothbrush` bàn chải (app coi là bút) | Vật dài, bé ngã khi đang ngậm có thể đâm vào họng [4, chưa kiểm]. Trên ảnh nháp, 7 trong 12 "bàn chải" của YOLO thật ra là bút. |
| **NGUY HIỂM** | `remote` điều khiển, `mouse` chuột, `keyboard` bàn phím, `clock` đồng hồ | Có thể chứa pin. Pin cúc trong điều khiển là nguồn trẻ nuốt pin [3, chưa kiểm]. |
| **NGUY HIỂM** | `cell phone` điện thoại | YOLO hay gọi nhầm điều khiển, bút và dao thành điện thoại. |
| **NGUY HIỂM** | `sports ball` bóng | Bóng nhỏ và bi nằm trong nhóm gây hóc chết người nhiều nhất [1]. Camera không đo được cỡ bóng. |
| **NGUY HIỂM** | `vase`, `hair drier`, `toaster`, `frisbee`, `kite`, `baseball bat`, `baseball glove`, `skateboard`, `skis`, `snowboard`, `surfboard`, `tennis racket` | Không phải đồ để đưa vào miệng, hoặc YOLO hay gọi nhầm (3 trong 6 "gậy bóng chày" là bút). |

`person` là người nên không xếp mức. Các tên của model bổ sung (`coin`, `button_battery`, `marble`, `needle`...) đều là NGUY HIỂM.

Phần "vì sao" không có số nguồn là suy luận của nhóm và AI, chưa có tài liệu y tế. Nên nhờ người có chuyên môn xem lại bảng.

## Khi nào một vật "không báo" vẫn bị báo

- **Mạng phân loại thứ hai nói vật nguy hiểm.** Ví dụ YOLO gọi là cốc nhưng mạng kia nói là dao. Nghi ngờ thì CHÚ Ý, nghi liên tục 0,4 giây thì NGUY HIỂM.
- **YOLO chưa chắc tên** (điểm dưới 0,5). Vật đã được gọi tên chắc rồi thì giữ tên đó tới 0,35, để điểm dao động không làm báo nhầm.
- **Có vật khác ở miệng cùng lúc.** Vật có thể nguy hiểm luôn được xét trước, dù cốc ở gần miệng hơn.
- **Tay kia cầm dao hoặc kéo.**

Các ngưỡng 0,5, 0,35 và 2,5 là giá trị khởi đầu, chưa tinh chỉnh.

## Khi YOLO gọi sai tên

Ngày 23/12/2026 nhóm thử trước webcam và app hiện "hair drier" (máy sấy) dù không ai cầm máy sấy. Số liệu của phiên đó cho thấy cùng một vật, cùng một chỗ, mà tên đổi qua lại giữa máy sấy, điện thoại, bút và bánh donut. Có hai lỗi:

1. **Tên sai.** YOLO học tên "hair drier" từ 198 vật, ít nhất trong 80 tên. Trung vị là 6.097 vật mỗi tên.
2. **Đếm lại từ đầu.** App coi vật vừa đổi tên là vật mới, nên thời gian ở gần miệng về 0. Trong 26 giây đầu có 7 lần như vậy dù vật vẫn ở nguyên chỗ. Lỗi này làm báo chậm hoặc bỏ sót.

Cách sửa, ở `src/childsafe/vision/names.py`:

- **Một vật giữ một tên.** App cộng điểm các tên của cùng một khung hộp trong khoảng một giây gần nhất và dùng tên nhiều điểm nhất.
- **Nghi ngờ thì vẫn báo.** Dao, kéo, nĩa, bút được nhận ngay, không cần đợi đủ điểm, và không giữ tên lại cho vật đến sau. Tên "không báo" (cốc, đồ ăn...) phải nhiều điểm hơn mới thay được tên đang báo.
- **Đổi tên tại chỗ không làm đếm lại**, trừ khi một trong hai tên là loại "không báo" hoặc là dao, nĩa, kéo. Muỗng thay dao thì vẫn tính là vật mới.
- **`hair drier`, `toaster`, `baseball bat` không hiện nữa.** Vật chỉ có các tên này hiện là "vật chưa rõ" và vẫn báo như cũ.

| Đã đo | Trước | Sau |
|---|---|---|
| Số lần đếm lại dù vật ở nguyên chỗ (phát lại tên và khung hộp của phiên 23/12) | 7 | 0 |
| Số lần hiện "hair drier" trong phiên đó | 14 | 0 (hiện "vật chưa rõ") |

Đo thêm trên 1.194 vật cỡ cầm tay trong ảnh huấn luyện của Open Images. YOLO chưa học các ảnh này, và đây không phải phần chấm điểm:

- "hair drier" xuất hiện 3 lần, cả 3 đều sai (2 micro, 1 máy ảnh). "baseball bat" xuất hiện 6 lần, đều sai (5 bút, 1 micro). Mẫu này không có máy sấy hay gậy thật, nên không biết YOLO nhận đồ thật đúng bao nhiêu.
- Với các vật có tên tương ứng trong YOLO và được tìm thấy: tên đúng 501 trên 525 (95%) ở ảnh gốc, 349 trên 412 (85%) khi cắt gần và xoay nghiêng 25 đến 65 độ. **Cầm vật nghiêng thì YOLO dễ gọi sai tên hơn.**

**Chưa đo:** phiên 23/12 không có nhãn, nên chưa biết "vật chưa rõ" ở giây 4 đến 8 thật ra là gì. Các số 1 giây và 50% chồng nhau là giá trị khởi đầu, chưa tinh chỉnh. Nếu YOLO gọi sai suốt bằng một tên khác thì app vẫn hiện tên sai đó.

## Chọn đạo cụ khi đo hoặc demo

Muốn thấy NGUY HIỂM thì **đừng dùng** cốc, tô, chai, muỗng, sách hay thú bông. Điện thoại, điều khiển hoặc bóng mềm vẫn báo. Đo hai camera cũng vậy: đổi đạo cụ thì số lần báo đổi theo.

## Đã đo gì

Trên phần ảnh nháp (không phải phần chấm điểm), có 448 vật thật là nĩa, dao, kéo, bút hoặc đồng xu:

| | YOLO11m (máy có card NVIDIA) | YOLO11n (máy yếu) |
|---|---|---|
| Bị gọi bằng tên "không báo" hoặc "chỉ nhắc" | 10 | 4 |
| Trong đó mạng thứ hai nhận ra | 1 | 2 |
| Còn lại chỉ hiện CHÚ Ý (gọi là muỗng) | 7 | 2 |
| Còn lại im hẳn | 2 (một cây bút gọi là cốc, một cây nĩa gọi là tô) | 0 |

Đây là cái giá của luật mới: trước đây 9 vật này sẽ báo NGUY HIỂM nếu ở miệng. YOLO11n bị ít hơn vì nó bỏ sót nhiều vật hơn, không phải vì nó gọi tên đúng hơn.

**Chưa đo:** số lần báo nhầm giảm được bao nhiêu với người thật uống nước trước webcam.

## Camera không thấy được

- Chất trong cốc hay chai. Cốc đựng hóa chất vẫn **không báo**.
- Cốc bị vỡ, nắp chai rời, mắt thú bông đã lỏng.
- Vật nhỏ nằm trong cốc.

## Nguồn

1. American Academy of Pediatrics, [Choking Prevention for Babies & Children](https://www.healthychildren.org/English/health-issues/injuries-emergencies/Pages/Choking-Prevention.aspx). Đã mở và đọc ngày 23/12/2026.
2. Báo Thanh tra, [Cứu bé 17 tháng tuổi uống nhầm xăng đựng trong chai nước giải khát](https://thanhtra.com.vn/y-te-8CCF74D5E/cuu-be-17-thang-tuoi-uong-nham-xang-dung-trong-chai-nuoc-giai-khat-54A937C3.html), 29/03/2018. Đã mở và đọc ngày 23/12/2026.
3. **[Chưa kiểm]** U.S. CPSC, [cảnh báo về pin cúc, 2011](https://www.cpsc.gov/Newsroom/News-Releases/2011/CPSC-Warns-As-Button-Battery-Use-Increases-So-Do-Battery-Related-Injuries-and-DeathsToddlers-and-Seniors-Most-Often-Injured-in-Battery-Swallowing-Incidents). Mới thấy qua kết quả tìm kiếm, trang chặn đọc tự động. Nhóm cần tự mở xem.
4. **[Chưa kiểm]** [Buccal Abscess Caused by Toothbrush Trauma](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC10374434/). Mới thấy qua kết quả tìm kiếm. Nhóm cần tự mở xem.
5. Tham vấn chuyên môn trực tuyến ngày 31/12/2026 với BS. Nguyễn Thụy Minh Thư, Bộ môn Nhi khoa, Đại học Y Dược TP. Hồ Chí Minh (có phiếu xác nhận lưu trong hồ sơ ViSEF; bác sĩ góp ý chuyên môn và không chịu trách nhiệm kiểm định thiết bị y tế): xác nhận thứ tự danh mục vật, khuyến nghị nâng ly thủy tinh (`wine glass`) lên mức NGUY HIỂM, đặt ngưỡng báo nhầm tối đa 3 lần/giờ, đề xuất thông điệp cảnh báo "Trẻ có thể đang cầm vật nguy hiểm", và nêu rõ ranh giới không ngoại suy từ người lớn sang trẻ 1 đến 4 tuổi (thói quen bò, chiều cao dưới 1 m, tỉ lệ đầu/thân trẻ em 1/3 đến 1/4 so với người lớn 1/6 đến 1/7).
