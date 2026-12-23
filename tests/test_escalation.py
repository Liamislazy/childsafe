"""A CAUTION that lasts reaches the phone once as urgent; meals and hands at the face never do."""
import time
from types import SimpleNamespace

from browser_client import CameraClient as TestClient

from childsafe.alerts.escalation import CautionEscalation, escalates
from childsafe.alerts.processor import CAUTION, DANGER, NORMAL
from childsafe.web.app import create_app
from test_web_runtime import image, runtime

OBJECT = 'uncertain object near mouth'


def run(esc, frames):
    """frames: (t, level, reason) -> times at which update() escalated."""
    return [t for t, level, reason in frames if esc.update(level, reason, t)]


def test_lasting_caution_escalates_once_per_episode():
    esc = CautionEscalation(after_s=5, gap_s=1)
    frames = [(i * .5, CAUTION, OBJECT) for i in range(21)]          # 0..10 s of caution
    assert run(esc, frames) == [5.]
    assert esc.active
    # A short gap keeps the episode; a long one ends it and the next caution may escalate again.
    assert run(esc, [(10.5, NORMAL, ''), (11., CAUTION, OBJECT)]) == []
    assert run(esc, [(12.5, NORMAL, '')] + [(13 + i * .5, CAUTION, OBJECT) for i in range(13)]) == [18.]


def test_a_gap_longer_than_gap_s_restarts_the_count():
    esc = CautionEscalation(after_s=5, gap_s=1)
    assert run(esc, [(0, CAUTION, OBJECT), (3, CAUTION, OBJECT), (5, CAUTION, OBJECT)]) == []   # 3 s silent gap
    assert not esc.active


def test_danger_in_the_episode_needs_no_escalation():
    esc = CautionEscalation(after_s=5, gap_s=1)
    frames = [(0, CAUTION, OBJECT), (1, DANGER, 'knife or scissors held in hand')] + \
             [(1 + i * .5, CAUTION, OBJECT) for i in range(1, 20)]
    assert run(esc, frames) == [] and not esc.active


def test_meals_and_hands_at_the_face_do_not_escalate():
    for reason in ('food near mouth', 'fork held in hand', 'mouth hidden by hand',
                   'hand near face; no localized object evidence', 'safe object at mouth for long'):
        assert not escalates(reason), reason
        assert run(CautionEscalation(5, 1), [(i * .5, CAUTION, reason) for i in range(21)]) == []
    for reason in (OBJECT, 'possible knife or scissors in hand', 'unsafe object approaching',
                   'caution held: object was just at the mouth', 'fork held in hand; uncertain object near mouth',
                   'hand near face; no localized object evidence; uncertain object near mouth', ''):
        assert escalates(reason), reason


def test_zero_turns_escalation_off():
    assert run(CautionEscalation(after_s=0), [(i, CAUTION, OBJECT) for i in range(20)]) == []
    assert CautionEscalation.from_config({'phone_alerts': {'caution_escalate_s': 0}}).enabled is False
    assert CautionEscalation.from_config({}).after_s == 5.


def test_web_demo_sends_one_urgent_alert_and_keeps_the_level_caution(monkeypatch):
    now = [0.]
    monkeypatch.setattr('childsafe.web.app.time', SimpleNamespace(perf_counter=lambda: now[0], strftime=time.strftime))
    monkeypatch.setattr('childsafe.pipeline.time', SimpleNamespace(perf_counter=lambda: now[0]))
    sent = []
    demo = runtime('other')
    demo.notifier = SimpleNamespace(alert=lambda *a: sent.append(a), frame=lambda: None, status={'last_error': ''}, url='https://x', close=lambda: None)
    process = demo.pipeline.process

    def caution(*args, **kwargs):     # the camera keeps seeing an unclear object at the mouth
        scene, extra, out = process(*args, **kwargs)
        out.update(level=CAUTION, reason=OBJECT, notify_level=CAUTION, notify_reason=OBJECT)
        return scene, extra, out
    demo.pipeline.process = caution
    client = TestClient(create_app(demo))
    try:
        replies = []
        for index in range(80):           # 8 s at 10 frames per second
            now[0] = index * .1
            replies.append(client.post('/api/frame', content=image()).json())
    finally:
        demo.close()
    assert [a[0] for a in sent] == [CAUTION, DANGER]
    assert sent[1][1] == 'ChildSafe: NGUY HIỂM' and 'kéo dài 5 giây' in sent[1][2]
    assert all(r['level'] == CAUTION for r in replies)
    assert not replies[10]['escalated'] and replies[-1]['escalated'] and replies[-1]['escalate_after_s'] == 5.
