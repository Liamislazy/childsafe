# Runtime sản phẩm: chạy, thử và báo cáo

Cập nhật 18/10/2026. Phạm vi: vật nguy hiểm tiến sát vùng miệng trên ảnh, một
camera, các người có ID tạm thời. Không xác nhận tiếp xúc vật lý, nuốt hay nghẹn.
Chưa hiệu chuẩn camera thật; bút/đũa/đồng xu chưa có detector riêng. Không tự đổi
`calibrated`/`complete_object_coverage` để giao diện hiện xanh.

Cập nhật chống báo nhầm 21/10: tay gần mặt đơn thuần không khởi tạo cảnh báo. Cần vị trí vật;
ứng viên chưa có mask chắc chắn cần tồn tại theo thời gian. Mất quan sát chỉ giữ bằng chứng tối đa
0,8 giây, tay che mặt không tự gia hạn. Xem `docs/face_touch_fix_2026_10_21.md` để biết giới hạn còn lại.

Cập nhật vật nhỏ 21/10: thử tìm tay trong vùng nhỏ khi bị bỏ sót, dò vật theo từng
tay và giữ hộp vật khi mask hỏng làm ứng viên CAUTION. Các lượt phụ có kiểm tra
ngân sách thời gian; vẫn chưa có detector bút và chưa kiểm chứng bút ở 2 m.
Xem `docs/distant_object_fix_2026_10_21.md` trước khi thử lại.

## Chạy trên máy hiện tại

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_web_demo.ps1
```

Mở `http://127.0.0.1:8000`, chọn **Bật camera**. Một tab sở hữu phiên camera;
tab khác không được trộn frame hoặc reset phiên đó. Camera/micro không tự bật
khi mở trang; đợt này không thu âm. Ảnh trong RAM, không ghi video.

Nút **Tải ảnh kiểm tra** chỉ tải một PNG nguyên khung khi người dùng chủ động bấm lúc camera đang bật.
Không kèm overlay/nhãn dự đoán, không tự ghi ảnh hay upload. Người dùng tự review và gán nhãn nếu
dùng ảnh để chuẩn bị dữ liệu; chỉ thu người lớn đồng ý tham gia hoặc đạo cụ theo quy trình thử.

Launcher chọn checkpoint local đầu tiên tồn tại. Mặc định là MobileNetV3-Large
(10 lớp ChildSUn, chia theo nhóm, không có lớp "other"); robust + other chỉ còn là
dự phòng khi thiếu checkpoint MobileNet. `/api/info` cho biết model
thực tế, hash config/classifier/detector và phạm vi kết quả. Model cần đặt local;
không tự tải khi thiếu. Kết quả NORMAL khi thiếu quan sát có màu xám, không phải safe.
Khi chưa có nguy cơ và ảnh không cho thấy rõ miệng (`image_observation=unobservable`),
thẻ người hiện thanh xám **KHÔNG KẾT LUẬN · camera không nhìn rõ** thay cho NORMAL.
Nhãn YOLO `pen` là lớp `toothbrush` của COCO được đổi tên (COCO không có lớp bút); đây
không phải detector bút và nĩa hay vật mảnh khác cũng có thể hiện nhãn này.
Dao hoặc kéo mà YOLO gắn với bàn tay một người (độ tin cậy ≥ 0,6; trong 0,6 s gần nhất có
ít nhất hai khung và ít nhất một nửa số khung thấy dao/kéo, kéo dài ≥ 0,2 s) được báo
**NGUY CƠ CAO** ở bất kỳ vị trí nào, không cần gần miệng (`rules.held_sharp_*`); phát hiện
yếu hơn chỉ báo cần chú ý. YOLO hay nhầm dao với kéo nên lý do ghi "knife or scissors".
Nĩa cầm trên tay, cùng cách bỏ phiếu đó, chỉ báo **CHÚ Ý** (`rules.held_caution_labels`), vì
cầm nĩa khi ăn là bình thường; nĩa gần miệng vẫn có thể thành NGUY HIỂM theo luật vùng miệng.
Khi tay nắm cán dao, MediaPipe thường không thấy bàn tay (0/113 khung trong một lần thử
webcam); lúc đó dao/kéo nằm ít nhất một nửa trong khung của đúng một người không có tay
quan sát được cũng được tính là đang cầm. Vì vậy dao trên bàn nằm trong khung người, khi
không thấy tay, cũng có thể bị báo. Dao/kéo nằm ngoài khung người không kích hoạt quy tắc
này. Ngưỡng chưa hiệu chỉnh.

**Trẻ em hay người lớn** (`age_group`, `src/childsafe/vision/age_group.py`): mỗi người được
đoán theo tỉ lệ bề rộng mặt / chiều cao khung người, chỉ tính khi người đứng thẳng và cả thân
nằm trong ảnh. Người bị đoán là **người lớn** không phát cảnh báo; **trẻ em** và **chưa rõ tuổi**
cảnh báo như cũ, nên mọi trường hợp nghi ngờ đều nghiêng về phía báo. Khi chỉ thấy người lớn,
trạng thái chung là "chỉ thấy người lớn; chưa thấy trẻ để kết luận". Ngưỡng là giá trị khởi đầu
chọn theo lập luận, chưa đo, chưa từng kiểm tra trên trẻ thật. Khi người lớn đóng vai trẻ (demo
của nhóm, phiên thử người lớn) phải tắt bằng `--no-age-filter`; `profile_live_session.py` tự tắt.

**Đồ ăn hay đồ vật khác** (`food`, `alerts/hazards.py` `food_category`): vật trong tay là đồ ăn khi
YOLO gọi tên một lớp đồ ăn của COCO (chuối, táo, bánh mì kẹp, cam, bông cải, cà rốt, xúc xích, pizza,
bánh vòng, bánh ngọt), hoặc, chỉ khi YOLO không gọi tên gì, khi bộ phân loại ChildSUn nói "fruit".
Đồ ăn gần miệng vẫn là **CHÚ Ý** trên màn hình (thức ăn là nguyên nhân hóc thường gặp) với lý do
"Bé đang ăn", nhưng không gửi điện thoại (`food.notify_phone: false`). Không bao giờ áp dụng cho
NGUY HIỂM hay dao/kéo/nĩa trong tay. Cơm, bún, phở và phần lớn món Việt không có trong danh sách
COCO nên không được coi là đồ ăn. Ngưỡng là giá trị khởi đầu, chưa tinh chỉnh.

**Tên chi tiết hơn** (`many_names`, từ 24/12/2026): vật gần tay hoặc miệng được đọc thêm một tên trong danh sách
693 tên tiếng Việt, nhờ file `names.pt` cạnh `best.pt`. Tên này để người xem đọc; nó chỉ hạ mức cho đồ ăn mềm mà YOLO
không có tên (bánh mì, mì...) và bỏ im lặng cho vật nguy hiểm bị gọi là cốc hay muỗng. Chi tiết: [ten_vat.md](ten_vat.md).

**Mọi vật không phải đồ ăn ở sát miệng là NGUY HIỂM** (`rules.any_object_danger: true`, quyết định
05/12/2026): cùng điều kiện bằng chứng như dao (vùng vật đáng tin, ở gần miệng ≥ 0,5 s).
Từ 23/12/2026 có ngoại lệ (`object_harm`): cốc và tô không báo gì, chai, muỗng, ly, thú bông, sách
chỉ hiện CHÚ Ý trên màn hình. Bảng đầy đủ và lý do: [phan_loai_vat.md](phan_loai_vat.md). Chỉ có khung vật (vị trí chưa chắc) thì vẫn là CHÚ Ý. Số lần báo nhầm
chưa được đo. Đặt `false` để chỉ các vật nguy hiểm đã định nghĩa (dao, kéo, nĩa…) mới lên NGUY HIỂM.

**Số người tối đa** (`runtime.max_people`, mặc định 6, `--max-people 1..10`): vượt số này thì mọi
người đang theo dõi bị coi là không rõ danh tính và không ai đạt NGUY HIỂM. Mỗi người thêm một
lượt tìm mốc mặt và tay mỗi khung, nên khung chậm hơn.

```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_web_demo.ps1 -NoAgeFilter -MaxPeople 6
```

```powershell
powershell -ExecutionPolicy Bypass -File scripts/stop_web_demo.ps1
```

CLI trực tiếp, ghi số liệu khi yêu cầu:

```powershell
.venv\Scripts\python scripts/run_webcam.py --camera 0 --ckpt outputs/with_other/runs/efficientnet_b0_group_robust/best.pt --log-features --condition elevated_dev
```

URL camera vẫn qua `--source-env`, không ghi URL/mật khẩu vào command/Git/manifest.
Hàng đợi một slot ưu tiên ảnh mới, log số lần slot bị ghi đè. Giới hạn tuổi ảnh
kiểm tra trước inference và trước xuất bằng chứng; frame hết hạn không tăng dwell.
Nguy cơ cũ chỉ được giữ ngắn theo cấu hình, sau đó kết thúc do mất quan sát.

## Chuẩn bị một phiên dev/test

Chỉ thử với người lớn đồng ý hoặc ma-nơ-canh, đạo cụ tù/lớn và không đưa vật vào
miệng. Người lớn đồng ý tham gia không đồng nghĩa trường đã duyệt quy trình;
hỏi giáo viên về yêu cầu của trường trước khi thu dữ liệu đánh giá. Không dùng
video trẻ thật. Observer ghi nhãn riêng, không lấy mức cảnh báo làm ground truth.

```powershell
.venv\Scripts\python scripts/scenario_session.py --id dev01 --split dev --subject adult01 --condition high_720p_bright --ckpt outputs/with_other/runs/efficientnet_b0_group_robust/best.pt --consent-confirmed
```

Thư mục `outputs/scenarios/dev01` chứa manifest, config đóng băng và hai template
nhãn. Subject là mã ẩn danh ổn định; không ghi tên/số điện thoại. Tạo test bằng
người khác; công cụ từ chối cùng subject ở dev và test. `--kind doll` dành cho
ma-nơ-canh. Không xem ma-nơ-canh như bằng chứng chuyển giao sang trẻ.

Trong web, observer chọn tình huống rồi **Đánh dấu bắt đầu/kết thúc**. Các nút chỉ
ghi timestamp và nhãn, không thay đổi nguy cơ. Nhãn có ba giá trị:

- `unsafe_mouthing`: sự kiện đạo cụ tiến sát vùng miệng theo tiêu chí dàn cảnh
  đã thống nhất; không nhãn nghẹn hoặc xác nhận tiếp xúc thật.
- `non_event`: khoảng observer đã xác nhận không có sự kiện mục tiêu.
- `uncertain`: chưa rõ; không đưa vào thời gian âm tính.

Kết thúc nhãn trước khi tắt camera. Nhãn chưa kết thúc không được tự điền end
hoặc đưa vào đánh giá. Tải số liệu, nhãn và thông tin phiên **trước khi reset/bật
phiên mới**. Lưu số liệu thành `features.csv`, nhãn thành `annotations.csv` trong
thư mục phiên. Từ `session.json`, điền `start_s,end_s` vào `manifest.json`; giữ
`annotation_scope=camera` nếu không có mapping ID độc lập đáng tin cậy.

Một manifest chứa đúng một runtime epoch; reset/reconnect cần phiên riêng và
phân tách CSV theo session_id trước khi báo cáo. Với scope `person`, annotations
có thêm `person_id`; người không được phát hiện vẫn phải được ghi nhãn và vào
mẫu số recall. Không suy ra danh tính thật từ ID tracker; camera-level annotation
vẫn hữu ích khi mapping không xác minh được.

Timestamp nhãn là lúc server nhận thao tác observer; độ trễ thao tác con người
chưa đo. Frame browser dùng thời điểm snapshot, không phải camera sensor capture.
Độ trễ event báo cáo không được gọi là độ trễ lâm sàng/cảm biến chính xác.

## Hiệu chuẩn dev và đóng băng test

Observer ghi `observation_labels.csv` với `session_id,person_id,t,mouth_observable`
(0/1), độc lập với cờ của model. Có cả mẫu thấy rõ và không thấy rõ, timestamp
khớp feature. Chỉ dùng dev:

```powershell
.venv\Scripts\python scripts/calibrate_observation.py outputs/scenarios/dev01
```

Đầu ra `outputs/quality_proposal/proposed_config.json` là **đề xuất** min-face và
sharpness trên dev. Không hiệu chuẩn jitter/che khuất/tất cả góc; `calibrated=false`
được giữ. JSON được đọc trực tiếp để không đổi số khoa học qua YAML, hash config
được kiểm tra. Dùng cấu hình đề xuất cho các phiên dev mới và xem lỗi, sau đó
chốt ngưỡng trước khi thu test mới; không tune bằng kết quả test.

Mỗi phiên test phải tạo bằng đúng config/model chạy thực tế. CSV chứa hash runtime;
report từ chối hash khác manifest hoặc mã nguồn khác phiên đã thu. Giữ revision
mã nguồn của phiên để replay; không sửa config.json sau khi đã tạo phiên.
Model lỗi/thiếu hoặc metadata cũ thiếu provenance không được giả vờ là phiên đã
kiểm chứng; dùng evaluator legacy hiện có với giới hạn rõ.

## Báo cáo

```powershell
.venv\Scripts\python scripts/report_product_sessions.py outputs/scenarios --split dev --out outputs/product_dev.json
.venv\Scripts\python scripts/report_product_sessions.py outputs/scenarios --split test --out outputs/product_test.json
.venv\Scripts\python scripts/report_runtime_profile.py outputs/scenarios/dev01/features.csv
```

Báo cáo mới có recall tổng/quan sát được, CAUTION-or-DANGER riêng, FA trên thời
gian âm tính rõ nhãn, latency median/p90, coverage theo toàn thời gian khai báo,
baseline và ablation smoothing/temporal/object gate. Một alarm kéo dài vào đoạn
âm tính vẫn bị tính báo nhầm dù nó cũng trùng sự kiện dương tính. Unknown không
được tính âm tính. Khoảng tin cậy Wilson/Poisson được ghi cùng giả định; các lần
diễn lặp có thể không độc lập. Không dùng 0 báo nhầm trong đoạn ngắn để hứa không
báo nhầm. Test không có sự kiện/âm tính trả metric null thay vì số hoàn hảo.

Coverage `observable` bao gồm cả giới hạn model/calibration, nên có thể bằng 0
ở cấu hình chưa hiệu chuẩn. Không bỏ các đoạn đó khỏi recall tổng. Test legacy
thiếu quality trả coverage không xác định. Ablation ROI/detector cần các phiên mới
đối chứng tương ứng; replay chỉ thay rule, không tái tạo detector khác từ CSV.

Từ bản rà soát 18/10, báo thêm `image_observation_coverage`: tỷ lệ ảnh có miệng/tay
đủ rõ theo gate hiện tại, độc lập với cờ hiệu chuẩn và phạm vi lớp vật. Đây không
phải xác nhận mô hình đúng hoặc không có che khuất. `observation_coverage` vẫn giữ
định nghĩa nghiêm ngặt; cả hai dùng toàn thời gian phiên làm mẫu số.

Report, grid và tradeoff dùng chung phiên bản metric `explicit-exposure-v2`:

```powershell
.venv\Scripts\python scripts/evaluate_alerts.py grid --sessions outputs/scenarios --split dev --out outputs/grid_dev.json
.venv\Scripts\python scripts/evaluate_alerts.py tradeoff --sessions outputs/scenarios --split dev --out outputs/tradeoff_dev.json
.venv\Scripts\python scripts/evaluate_alerts.py report --sessions outputs/scenarios --split dev --config outputs/grid_dev_config.json --out outputs/tuned_dev.json
```

Chốt cấu hình đề xuất trước khi thu các phiên test mới. Report test dùng config
được đóng băng trong từng phiên; không dò nhiều ngưỡng trên test. Bộ đọc kiểm tra
subject dev/test, config, model và mã nguồn như lệnh report trước đây. Grid cần
có cả sự kiện dương và đoạn âm rõ nhãn, cùng cấu hình thu dữ liệu.
Đường CSV/báo cáo lịch sử của `evaluate_alerts.py` chỉ được bật bằng
`--legacy-metrics`; số từ đó có định nghĩa khác và không được ghép với báo cáo sản phẩm.

Timing gồm detector/landmarks/classifier/quality/other, peak memory toàn process,
processed FPS/gap và slot overwrites nếu CLI. Không đếm mỗi dòng người như một
frame. Memory không phải bộ nhớ riêng của một model. Warmup đánh giá hiệu năng
riêng, nhưng các sự kiện khởi động vẫn phải giữ trong recall toàn phiên.
Event CSV có session_id, lý do kết thúc và quality tại lúc bắt đầu sự kiện;
không dùng snapshot quality đó để suy ra coverage toàn sự kiện.

Đo toàn luồng tại máy trình diễn bằng người lớn đã đồng ý hoặc ma-nơ-canh:

```powershell
.venv\Scripts\python scripts/profile_live_session.py --source 0 --kind adult --consent-confirmed --condition elevated-720p-1person-bright --ckpt outputs/with_other/runs/efficientnet_b0_group_robust/best.pt --seconds 60 --width 1280 --height 720 --max-people 1 --cpu-threads 2 --out outputs/profile/elevated-720p-1person
```

Lặp lại cùng tình huống với 1/2/4 người và 480p/720p/1080p; ghi rõ camera có thực
sự trả độ phân giải yêu cầu hay không (kích thước ảnh gốc trong feature). Model,
thiết bị, cấu hình, timing từng bước và frame vượt ngân sách được lưu trong JSON.
Không lưu ảnh/video hoặc URL kết nối. Phiên đo hiệu năng này không có nhãn sự kiện;
không dùng nó để công bố recall/FA. Khi không có frame, thời gian thực vẫn được tính.
Luồng URL dùng `--source-env TEN_BIEN_MOI_TRUONG`; không dán URL có thông tin kết
nối vào lệnh, config, condition hoặc Git.

Mặc định chỉ một crop YOLO phụ/frame, luân phiên các người cần kiểm tra; toàn khung
vẫn chạy mỗi frame hợp lệ. Có thể so sánh `detector.roi_budget_per_frame=1` với `4`
trên các phiên dev đối chứng. Giới hạn công việc không chứng minh recall được giữ
nguyên. Giữ `stale_frame_s`/`max_gap_s` cho đến khi có đo dev, không tăng chỉ để làm
cho DANGER xuất hiện trên máy chậm.

## Nghiệm thu thực tế còn lại

Chạy ma trận trong `product_runtime_plan_to_2026_10_24.md`: camera ngang/cao,
mặt thẳng/nghiêng/quay lưng, 480p/720p/1080p, sáng/tối, 1/2 người, giao nhau,
che khuất, vật dài và ngắt nguồn. Bốn người là stress test. Đề xuất 60 sự kiện
test và hai giờ nền; ghi số thực tế nếu thiếu, không coi đây là chứng nhận an toàn.

Chưa có cảnh thử hợp lệ thì chưa có recall/FA/latency camera thực tế hoặc hiệu
quả ở trẻ. Bộ test tổng hợp, ảnh vật và luồng canvas chỉ kiểm chứng phần mềm.

Luồng crop theo người nằm trong `vision.people`; IMAGE mode của MediaPipe không
giữ tracker nội bộ giữa các người khi tái sử dụng model. Bộ lọc thời gian của dự án
vẫn riêng theo ID. Cần đo lại chi phí trên camera thật, đặc biệt bốn người. Quy trình
checklist và ghép export nằm trong `targeted_camera_trials.md`.

## Vật ở sát miệng khi không thấy tay (2026-12-06)

Trước đây vật chỉ được gán cho người khi MediaPipe tìm thấy bàn tay ở gần. Khi
nắm tay che mất tay, hoặc vật ngậm ở miệng mà tay để chỗ khác, vật bị bỏ qua. Nay:

- `quality.mouth_claim`: một vật chưa có tay nhận, có hộp chạm tới miệng của đúng
  một người (≤ `mouth_claim_face_widths` bề rộng mặt), nằm phần lớn trong hộp người
  đó và không to quá `mouth_claim_max_size_face_widths` bề rộng mặt, được gán cho
  người đó (`mouth_claimed` trong log). Khoảng cách vẫn đo từ mask đến miệng; các
  cổng mask đáng tin, mask ổn định và dwell giữ nguyên. Hai người cùng gần thì không gán.
- `quality.mouth_decides_owner` (từ 24/12/2026): khi tay của nhiều người cùng ở gần
  một vật, vật thuộc về người có miệng ở sát nó (cùng hai giới hạn trên), dù tay ai
  đang gần hơn. Vật nằm giữa hai người mà không phải dao, kéo, nĩa thì không còn
  khóa cảnh báo của cả hai. Trước đó, bé ngậm bàn chải cạnh ba mẹ không có báo gì.
- `quality.mouth_claim_small_face_widths`: vật nhỏ (≤ 1,5 bề rộng mặt) ở sát miệng chỉ
  cần một phần mười nằm trong hộp người, và chỉ khi không ai giữ được hơn nửa vật.
  Lý do: với người cúi trên bàn, YOLO hay chỉ khoanh phần thân trên. Đo trên ảnh phát
  triển (mỗi ảnh chiếu đứng yên như một đoạn video ngắn, cả hai thay đổi cùng lúc):
  ảnh cần báo được báo từ 39 lên 44 trên 122; ảnh không có gì gần miệng mà vẫn báo từ
  40 lên 42 trên 250, hai ảnh thêm đều vì dao hoặc nĩa cầm trên tay.
  Bộ mô hình nhẹ (yolo11n, MobileNet): từ 28 lên 33 trên 122 và từ 12 lên 13 trên 120.
- `detector.roi_mouth_without_hand`: người không thấy tay vẫn được quét phóng to
  một ô vuông `roi_mouth_scale` bề rộng mặt quanh miệng.
- `start_web_demo.ps1 -Accurate` chọn YOLO11m-seg khi có GPU CUDA. KHÔNG bật mặc định: trên
  laptop RTX 3050, một phiên webcam 70 giây (2026-12-06) có khung ~0,22 s và 63% khung quá
  `runtime.stale_frame_s` (0,25 s) nên bị bỏ; mask vật gần như không bao giờ ổn định
  (0,5% khung). Đo trên ảnh mẫu: phần detector ~50 ms với s, ~133 ms với m (640×480).

Các giá trị là điểm khởi đầu, CHƯA tinh chỉnh trên dev. Với `rules.any_object_danger`,
gán thêm vật cũng có thể làm tăng báo động NGUY HIỂM nhầm; chưa đo số báo nhầm/giờ.

## Chớp nháy trên trang demo (2026-12-06)

Phiên webcam 36 giây, 1 người cầm điện thoại ở miệng, YOLO11s: khung ~0,23 s (~4,4 khung/giây),
21% khung quá `runtime.stale_frame_s` (0,25 s). Hai nguyên nhân chớp:

- Khung quá hạn bị coi là không quan sát được, nên trang nháy KHÔNG KẾT LUẬN (hoặc xoá
  khung vẽ khi kết quả về muộn). Nay trang giữ kết quả tốt gần nhất tối đa
  `smoothing.lost_hold_s` (0,8 s, gửi qua `/api/info` là `display_hold_s`). Mức cao hơn
  không bao giờ bị giữ lại. Chỉ là hiển thị: trạng thái cảnh báo và log trên server không đổi.
- Điểm YOLO của cùng một vật dao động quanh `min_mask_conf` 0,6 (0,41–0,85, trung vị 0,59),
  nên mask chỉ đáng tin xen kẽ và chỉ 7% khung có mask ổn định. Nay có `quality.mask_conf_hold`
  (0,45, CHƯA tinh chỉnh): cùng vật vừa có mask đáng tin ở khung trước thì giữ đáng tin khi
  điểm ≥ 0,45. Vật mới vẫn cần 0,6. Điều này làm NGUY HIỂM dễ đạt hơn; chưa đo báo nhầm/giờ.

## Phản hồi nhanh hơn (2026-12-23)

Các mốc 0,25 giây ở hai mục trên đã đổi: khung được dùng tới 0,5 giây, hai khung được cách nhau
0,5 giây, và NGUY HIỂM cần 0,4 giây ở gần miệng tính từ khung đầu tiên. Lý do, số đo và cái giá:
[toc_do_phan_ung.md](toc_do_phan_ung.md).

## Chạy video có sẵn trên trang demo (2026-12-06)

Nút **Chạy video có sẵn** cho chọn một file video trên máy. Trình duyệt phát file ở tốc độ
thường từ một object URL và gửi từng khung qua `/api/frame` giống hệt webcam, nên cùng
pipeline, cùng giới hạn `stale_frame_s` và cùng cảnh báo (kể cả gửi điện thoại). Video
không tải lên mạng, không lưu lại; file hiển thị đúng chiều quay (webcam thì lật như gương).
Chỉ dùng video người lớn đóng vai với đạo cụ an toàn (`docs/ethics.md`).

Vì xử lý theo thời gian thực, số khung được xét bằng tốc độ máy (~4–5 khung/giây trên laptop
RTX 3050), không phải mọi khung của file. Trong trình duyệt nhúng của ứng dụng Claude, mỗi lần
nén khung sang JPEG mất ~1 s nên gần như mọi khung quá hạn; hãy dùng Chrome/Edge.
