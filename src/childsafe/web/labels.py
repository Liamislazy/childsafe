"""Presentation labels; numerical evidence and replay reasons remain unchanged."""
from childsafe.alerts.processor import HARMLESS_REASON, WATCH_REASON
from childsafe.vision.names import UNCLEAR
from childsafe.vision.vocabulary import vietnamese

REASONS = {
    'hand near face; no localized object evidence':'Tay gần mặt; chưa định vị được vật, không đủ để phát cảnh báo',
    'possible held object near mouth; localization uncertain':'Vật nghi ngờ gần miệng qua nhiều ảnh; định vị chưa đủ chắc chắn',
    'detected hazard near mouth in image':'Detector nhận vật thuộc nhóm nguy cơ gần vùng miệng trên ảnh',
    'unsafe object near mouth in image':'Vật thuộc nhóm nguy cơ gần vùng miệng trên ảnh',
    'object mask not temporally stable':'Vùng vật chưa ổn định qua thời gian',
    'object near mouth; category does not establish safety':'Vật gần vùng miệng; tên loại vật không xác nhận an toàn',
    'no observable person':'Chưa có người quan sát được',
    'no observable person; detector limited':'Chưa có người quan sát được; bộ định vị đang hạn chế',
    'poor exposure':'Ánh sáng vùng mặt không phù hợp',
    'blurred image':'Vùng mặt bị nhòe',
    'face too small':'Khuôn mặt có quá ít pixel ảnh gốc',
    'mouth too small':'Vùng miệng có quá ít pixel ảnh gốc',
    'hand too small':'Bàn tay có quá ít pixel ảnh gốc',
    'no observable hand':'Chưa quan sát rõ bàn tay',
    'head orientation unavailable':'Chưa xác định được hướng mặt',
    'mouth hidden by head orientation':'Hướng mặt không cho phép quan sát miệng',
    'unstable mouth landmarks':'Vị trí miệng chưa ổn định',
    'mouth not observable':'Chưa quan sát rõ miệng',
    'ambiguous association':'Chưa xác định chắc tay hoặc vật thuộc người nào',
    'detector unavailable':'Bộ định vị người/vật chưa sẵn sàng',
    'classifier unavailable':'Bộ phân loại vật chưa sẵn sàng',
    'elevated-view thresholds unvalidated':'Ngưỡng camera góc cao chưa được kiểm chứng',
    'object class coverage limited':'Các lớp vật được hỗ trợ còn hạn chế',
    'no reliable held-object mask evidence':'Chưa có vùng vật đủ tin cậy để xác nhận vị trí',
    'stale or invalid frame':'Ảnh đã cũ hoặc không hợp lệ',
    'source disconnected':'Nguồn camera bị ngắt',
    'frame expired during inference':'Ảnh đã hết hạn trong lúc xử lý',
    'object crop too small for classification':'Vùng vật quá nhỏ để phân loại',
    'landmark model unavailable':'Bộ xác định mốc chưa sẵn sàng',
    'something that is not food at the mouth; not identified':'Có vật lạ ở miệng, chưa nhận ra là gì',
    'knife or scissors held in hand':'Đang cầm dao hoặc kéo trên tay',
    'possible knife or scissors in hand':'Có thể đang cầm dao hoặc kéo',
    'fork held in hand':'Đang cầm nĩa trên tay',
    'adult; alerts not raised':'Người lớn: không phát cảnh báo',
    'only adults in view':'Chỉ thấy người lớn; chưa thấy trẻ để kết luận',
    'food near mouth':'Bé đang ăn: đồ ăn gần miệng (không gửi điện thoại)',
    'non-food object near mouth':'Vật không phải đồ ăn ở sát miệng',
}

FOOD_NAMES = {'banana':'chuối', 'apple':'táo', 'sandwich':'bánh mì kẹp', 'orange':'cam', 'broccoli':'bông cải',
              'carrot':'cà rốt', 'hot dog':'xúc xích', 'pizza':'pizza', 'donut':'bánh vòng', 'cake':'bánh ngọt',
              'fruit':'trái cây', 'food':'đồ ăn'}


def shown_name(label):
    """A detector name for the screen. An object whose name YOLO can hardly know says so instead of guessing."""
    return 'vật chưa rõ' if label == UNCLEAR else label


def object_name(label, finer=''):
    """The Vietnamese name of an object: the finer one when there is one, else YOLO's."""
    return vietnamese(finer) if finer else shown_name(label) if label == UNCLEAR else vietnamese(label or '')


# The crop classifier's own rough classes. 'other' says nothing a parent could use.
CLASS_NAMES = {'knife':'con dao', 'fork':'cái nĩa', 'spoon':'cái muỗng', 'scissors':'cái kéo', 'pen':'bút', 'coin':'đồng xu',
               'ball':'quả bóng', 'toy':'đồ chơi', 'fruit':'trái cây', 'food':'đồ ăn', 'socket':'ổ điện', 'sockets':'ổ điện',
               'heater':'máy sưởi', 'babyitems':'đồ em bé', 'other':''}


def food_name(food):
    return FOOD_NAMES.get(food) or vietnamese(food)


AGE_GROUPS = {'adult':'người lớn', 'child':'trẻ em', 'unknown':'chưa rõ tuổi'}


# Objects at the mouth that raise nothing or only the screen (object_harm in the config). `large object`: the too_big ones.
QUIET_OBJECTS = {
    'cup':'Cốc ở miệng: bé đang uống, không báo',
    'bowl':'Tô ở miệng: bé đang ăn uống, không báo',
    'tie':'Cà vạt hoặc khăn đeo cổ gần miệng: không báo',
    'large object':'Đồ lớn ở cạnh mặt (bàn, ghế, xe...): không báo',
    'spoon':'Bé đang ăn bằng muỗng (không gửi điện thoại)',
    'bottle':'Bé đang uống từ chai: xem trong chai là gì (không gửi điện thoại)',
    'wine glass':'Ly thủy tinh ở miệng: dễ vỡ, nên trông bé (không gửi điện thoại)',
    'teddy bear':'Thú bông ở miệng: xem mắt, cúc có lỏng không (không gửi điện thoại)',
    'book':'Sách ở sát miệng: trông để bé không nuốt giấy (không gửi điện thoại)',
}
HARM_NAMES = {'harmless':'không báo khi ở miệng', 'too_big':'đồ lớn, không báo', 'watch':'chỉ nhắc trên màn hình'}


def _one(reason):
    if reason in REASONS:
        return REASONS[reason]
    for template, ending in ((HARMLESS_REASON, 'không báo'), (WATCH_REASON, 'chỉ nhắc trên màn hình')):
        tail = template.format('')
        if reason.endswith(tail):
            name = reason[:-len(tail)]
            return QUIET_OBJECTS.get(name, f'{name} ở miệng: {ending}')


def reason_vi(reason):
    """The Vietnamese wording. The reasons of several people come joined with '; ', which some reasons also contain."""
    parts, out = (reason or '').split('; '), []
    while parts:
        n = 2 if len(parts) > 1 and _one('; '.join(parts[:2])) else 1
        text = '; '.join(parts[:n])
        out.append(_one(text) or text)
        parts = parts[n:]
    return '; '.join(out)
