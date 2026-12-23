# Cảnh báo NGUY HIỂM trên điện thoại (Render + Web Push)

Camera và AI vẫn chạy trên laptop. Khi mức chung của khung hình tăng lên **CHÚ Ý** hoặc
**NGUY HIỂM**, laptop gửi lên dịch vụ nhỏ trên Render đúng ba thứ: mức, lý do, giờ. **Không gửi
ảnh hay video.** Render đẩy thông báo xuống các điện thoại đã mở trang và cho phép thông báo
(Chrome trên Android).

Mỗi mức có thời gian nghỉ (`PhoneNotifier.REPEAT_S`): NGUY HIỂM tối đa một lần mỗi 20 s, CHÚ Ý
một lần mỗi 60 s và không gửi CHÚ Ý trong 60 s sau một NGUY HIỂM. Báo theo mức chung, không theo
từng người: trong một lần thử webcam, một người bị gán 5 số người trong 39 s và mỗi số mới từng
làm điện thoại báo lại.

Rung và chuông do Android quyết định theo cài đặt thông báo của Chrome cho trang này; trang web
không tự bật được. Nếu thông báo đến mà không rung: Cài đặt → Ứng dụng → Chrome → Thông báo →
mục `childsafe-alerts.onrender.com` → bật âm thanh, rung, hiện nổi (tên mục khác nhau giữa
HyperOS và One UI).

```
laptop (camera + AI) --chữ, có mã bí mật--> Render: services/notify --Web Push--> Chrome Android
laptop <---- đã hiện? đã trả lời? --------- Render <---- "đã hiện", "Tôi đang tới" ---- điện thoại
```

## Phụ huynh trả lời, và khi laptop mất liên lạc

- Thông báo có nút **Tôi đang tới**. Bấm xong, trang demo trên laptop ghi "Phụ huynh trả lời sau … giây".
  Nếu lúc bấm điện thoại mất mạng, thông báo hiện lại và nhắc bấm lần nữa.
- Trước khi có câu trả lời, trang demo ghi điện thoại đã hiện thông báo hay chưa.
- NGUY HIỂM thật mà không ai trả lời thì nhắc lại sau 30 giây và 60 giây, tối đa hai lần. CHÚ Ý và cảnh mô phỏng
  (Alt+Q…) không nhắc. **Mốc 30 giây là chọn tay, chưa thử với phụ huynh.**
- Có hai điện thoại trở lên: một người trả lời thì các máy khác nhận tin im lặng "đã có người trả lời".
- Khi camera chạy, laptop báo hiệu mỗi 15 giây. Im lặng 60 giây (sập máy, mất mạng, rút webcam, đóng tab) thì điện
  thoại rung và báo **MẤT LIÊN LẠC**. Bấm tắt camera thì chỉ có tin im lặng "đã tắt camera".
- Gửi lỗi vì mạng thì laptop thử lại sau 2, 5 và 10 giây.
- Mỗi cảnh báo thêm một dòng vào `outputs/phone_alerts/delivery.csv`: giờ, mức, thời gian tải lên, số giây tới khi
  hiện, số giây tới khi trả lời, số lần nhắc. Không có tên vật hay hình ảnh. Dùng file này để đo độ trễ thật.

## Thử khi không có điện thoại

**Điện thoại giả lập** chạy trong trình duyệt của laptop, không cần Render hay mạng:

| Muốn thử | Cách chạy |
|---|---|
| Cùng camera thật | Bấm đúp `demo-phone-test.cmd`, hoặc `web_demo.py --phone-sim` |
| Riêng phần điện thoại, không cần camera hay model | `.venv\Scripts\python scripts\phone_sim.py --fast` rồi mở `http://127.0.0.1:8010/sim` |

Trên điện thoại giả bấm **Quét mã QR** → **Bật báo động** → **Cho phép**. Có nút **Bấm link Zalo** để thử link mở sai ứng dụng. Trang có nút làm mất mạng, làm mạng chậm, cho
laptop sập, và mở thêm điện thoại cho phụ huynh thứ hai. `--fast` rút ngắn các mốc chờ (nhắc sau 10 giây, mất liên lạc
sau 12 giây). Khi chạy `--phone-sim`, điện thoại thật đã ghép **không** nhận cảnh báo.

Cài thêm một lần: `uv pip install --python .venv\Scripts\python.exe pywebpush==2.5.0 -r requirements-companion.txt`.
Đừng cài `services\notify\requirements.txt` vào `.venv`: file đó hạ phiên bản `fastapi` và `uvicorn` của demo.

| | Điện thoại giả lập | Điện thoại thật |
|---|---|---|
| Trang, mã nhận thông báo, dịch vụ | đúng bản thật | có |
| Mã hóa và chữ ký | thật, điện thoại giả tự giải mã | có |
| Máy chủ thông báo của Google | **bản giả** | có |
| Độ trễ thật, tiết kiệm pin, kiểu rung và cách hiện của từng hãng | **không thử được** | có |

## Cách nhanh cho buổi demo

Khi dịch vụ Render đã có (bước 1–2 bên dưới), chỉ cần làm **một lần** trên laptop demo:

```powershell
$env:CHILDSAFE_NOTIFY_TOKEN = "<ALERT_TOKEN>"
.venv\Scripts\python scripts\web_demo.py --notify-url https://<tên>.onrender.com --remember-phone
```

Lệnh này lưu URL và token vào `outputs/phone_alerts/settings.json` (git-ignored, không chia sẻ
file này). Bấm Ctrl-C để tắt. Mở trang, cửa sổ **Liên kết điện thoại** tự hiện; làm theo mục 3 một lần.

Từ đó, mỗi buổi demo:

1. Bấm đúp `demo.cmd` ở gốc repo. Trang demo tự mở khi model nạp xong (tối đa khoảng 1 phút),
   bộ lọc người lớn tắt sẵn để người lớn đóng vai trẻ, cảnh báo tự gửi tới điện thoại đã ghép.
2. Bấm **Bật camera**. Xong buổi demo, bấm đúp `demo-stop.cmd`.

Điện thoại không cần làm gì thêm: danh sách điện thoại đã ghép được laptop giữ bản sao và gửi lại
nếu dịch vụ khởi động lại. Nếu dịch vụ Render đang ngủ, laptop đánh thức nó khi demo bắt đầu; cảnh
báo đầu tiên có thể chậm khoảng 30–60 s (số liệu chưa đối chiếu với tài liệu chính thức của Render).
Chạy `web_demo.py --no-phone` để tắt gửi điện thoại một lần mà không xóa cấu hình đã lưu.

## 1. Tạo khóa và mã (một lần)

```powershell
uv venv .venv-notify --python 3.12
uv pip install --python .venv-notify\Scripts\python.exe -r services\notify\requirements.txt
.venv-notify\Scripts\python scripts\make_vapid_keys.py
```

Lệnh cuối in bốn dòng: `VAPID_PUBLIC_KEY`, `VAPID_PRIVATE_KEY`, `ALERT_TOKEN`, `MONITOR_CODE`.
Giữ riêng; không commit, không gửi vào nhóm chat. `MONITOR_CODE` là mã nhập trên điện thoại.

## 2. Tạo dịch vụ trên Render

1. Đẩy code lên GitHub (Render đọc `render.yaml` ở gốc repo).
2. Render → **New** → **Blueprint** → chọn repo `Liamislazy/childsafe` và nhánh có `render.yaml`.
3. Dán bốn giá trị ở bước 1 vào bốn biến môi trường Render hỏi, rồi **Apply**.
4. Khi deploy xong, mở `https://<tên>.onrender.com/api/health` phải thấy `{"ok":true,...}`.

Gói miễn phí: máy ngủ sau khoảng 15 phút không có truy cập và mất khoảng 30–60 s để thức dậy
(số liệu từ tài liệu bên thứ ba, chưa đối chiếu với trang chính thức của Render). Khi demo chạy,
laptop ping 10 phút một lần nên dịch vụ không ngủ, và tự khôi phục danh sách điện thoại nếu
dịch vụ khởi động lại (bản sao ở `outputs/phone_alerts/subscriptions.json`, không commit).

## 3. Liên kết điện thoại

Làm một lần cho mỗi điện thoại Android. Người dùng chỉ làm ba việc:

1. Mở **máy ảnh**, đưa vào mã vuông trên laptop, bấm vào dòng chữ hiện ra.
2. Bấm nút to **Bật báo động**.
3. Bấm **Cho phép**.

Điện thoại rung thử một lần rồi hiện "Xong rồi!". Laptop tự mở cửa sổ mã khi chưa có điện thoại nào, và chỉ theo đúng bước
mà điện thoại đang đứng, để người bên cạnh đọc cho người dùng nghe. Chỉ báo xong khi thông báo thử đã hiện trên máy.

| Tình huống | Điện thoại tự hướng dẫn |
|---|---|
| Không biết quét mã, hoặc ở xa | Trên laptop bấm **Chép link**, gửi qua Zalo. Người nhận bấm vào link. |
| Link mở trong Zalo hoặc Facebook | Hiện nút to **Mở bằng Chrome** |
| Lỡ bấm "Chặn" | Hiện ba bước bỏ chặn; bật xong thì trang tự chạy tiếp |
| Mất mạng giữa chừng | Báo mất mạng, có nút **Thử lại** |
| iPhone | Báo chưa dùng được, đề nghị dùng máy Android |

Ai có link hoặc mã QR cũng nhận được cảnh báo, nên chỉ gửi cho người nhà. Muốn đổi mã thì đổi `MONITOR_CODE` trên Render.

**Chưa thử với người lớn tuổi, và chưa thử trên điện thoại thật** các bước: nút Mở bằng Chrome, link gửi qua Zalo, tên mục trong
hướng dẫn bỏ chặn (có thể khác giữa các bản Chrome). Nếu bật tiết kiệm pin, Android có thể làm thông báo đến chậm.

## 4. Chạy demo có gửi cảnh báo

```powershell
$env:CHILDSAFE_NOTIFY_TOKEN = "<ALERT_TOKEN>"
.venv\Scripts\python scripts\web_demo.py --accurate --notify-url https://<tên>.onrender.com
```

`/api/info` có mục `phone_alerts` (số đã gửi, số điện thoại, lỗi gần nhất). Nếu gửi lỗi, giao diện
ghi “Chưa gửi được cảnh báo tới điện thoại”. Demo vẫn chạy bình thường khi mạng lỗi.

## Kiểm thử

```powershell
.venv\Scripts\python -m pytest -q tests\test_phone_alerts.py tests\test_phone_answers.py tests\test_phone_sim.py services\notify
```

Đã kiểm tra: mã hóa Web Push bằng khóa do script tạo được giải mã đúng ở phía nhận giả lập.
Ngày 23/12/2026 đã chạy hết đường đi với điện thoại giả lập: ghép đôi, nhận, trả lời, nhắc lại, trả lời khi mất mạng,
laptop sập. **Chưa kiểm tra** nút trả lời, nhắc lại và báo mất liên lạc trên điện thoại thật qua Google, độ trễ thực tế,
hay khi điện thoại khóa màn hình lâu.
