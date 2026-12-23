"""What the laptop does with the phone's answers. No network, no models."""
import time

import pytest

from childsafe.notify import PhoneNotifier


@pytest.fixture
def quick(monkeypatch):
    """The notifier's waits shortened, against a service that answers from `replies`."""
    for name, value in dict(REMIND_S=.2, POLL_S=.05, HEARTBEAT_S=.2, RETRY_S=(.05, .05), FOLLOW_S=2.).items():
        monkeypatch.setattr(PhoneNotifier, name, value)


@pytest.fixture
def laptop(quick, monkeypatch, tmp_path):
    """laptop(handler) -> (notifier, calls). handler(path, payload) stands in for the network."""
    made = []

    def make(handler):
        calls = []

        def request(self, method, path, payload=None):
            calls.append((path, payload))
            return handler(path, payload) or {}
        monkeypatch.setattr(PhoneNotifier, '_request', request)
        made.append(PhoneNotifier('http://127.0.0.1:9', 's', store=tmp_path / 's.json'))
        return made[-1], calls
    yield make
    for notifier in made:
        notifier.close()


def wait(condition, seconds=5.):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(.02)
    return False


def test_unanswered_danger_is_reminded_and_the_answer_stops_it(laptop, tmp_path):
    answered = []

    def handler(path, payload):
        if path == '/api/alert':
            return {'sent': 1, 'subscribers': 1, 'id': f'id{len(posts())}', 'took_s': 0.}
        if path.startswith('/api/alert/'):
            return {'seen_after_s': .1, 'acked_after_s': .5 if answered else None}
    notifier, calls = laptop(handler)
    posts = lambda: [p for path, p in calls if path == '/api/alert']
    notifier.alert(2, 'ChildSafe: NGUY HIỂM', 'Dao · 10:00:00')
    assert wait(lambda: notifier.last_alert() and notifier.last_alert()['reminders'] == 1 and len(posts()) == 2)
    assert posts()[1]['body'] == 'Nhắc lại, chưa ai trả lời: Dao · 10:00:00' and set(posts()[1]) == {'level', 'title', 'body'}
    answered.append(True)
    assert wait(lambda: notifier.last_alert()['acked_after_s'] is not None)
    time.sleep(.5)
    assert len(posts()) == 2
    rows = (tmp_path / 'delivery.csv').read_text(encoding='utf-8').splitlines()
    assert len(rows) == 2 and 'Dao' not in rows[1]          # times and level only


def test_caution_and_demo_scenes_are_not_reminded(laptop, tmp_path):
    notifier, calls = laptop(lambda path, p: {'sent': 1, 'subscribers': 1, 'id': 'x'} if path == '/api/alert' else {})
    notifier.alert(1, 'ChildSafe: CHÚ Ý', 'b')
    time.sleep(.6)
    notifier.send(2, 'ChildSafe: NGUY HIỂM', 'cảnh mô phỏng')
    time.sleep(.6)
    assert len([1 for path, _ in calls if path == '/api/alert']) == 2


def test_alert_is_sent_again_after_a_network_failure(laptop, tmp_path):
    failures = [OSError(), OSError()]

    def handler(path, payload):
        if path == '/api/alert':
            if failures:
                raise failures.pop()
            return {'sent': 1, 'subscribers': 1, 'id': 'x'}
    notifier, _ = laptop(handler)
    notifier.send(2, 't', 'b')
    assert wait(lambda: notifier.status['sent'] == 1) and not failures and notifier.status['last_error'] == ''


def test_heartbeat_follows_the_camera_and_stops_when_frames_stop(laptop, tmp_path):
    notifier, calls = laptop(lambda path, p: {})
    beats = lambda: [p['watching'] for path, p in calls if path == '/api/heartbeat']
    time.sleep(.2)
    assert beats() == []                       # camera never started
    for _ in range(12):
        notifier.frame(); time.sleep(.05)
    assert beats().count(True) >= 2 and False not in beats()
    time.sleep(.5); frozen = len(beats()); time.sleep(.4)
    assert len(beats()) == frozen              # frames stopped by themselves: silence, so the service notices
    notifier.frame(); notifier.camera_off()
    assert wait(lambda: beats()[-1] is False)
    time.sleep(.3)
    assert beats().count(False) == 1


def test_a_locked_log_file_does_not_send_the_alert_twice(laptop, tmp_path):
    (tmp_path / 'delivery.csv').mkdir()          # writing fails, as when the file is open in Excel
    notifier, calls = laptop(lambda path, p: {'sent': 1, 'subscribers': 1, 'id': 'x'} if path == '/api/alert' else {})
    for body in ('một', 'hai'):                  # the second alert makes the first one's row be written
        notifier.send(2, 't', body)
        assert wait(lambda: [p['body'] for path, p in calls if path == '/api/alert'][-1:] == [body])
        time.sleep(.3)
    assert [p['body'] for path, p in calls if path == '/api/alert'] == ['một', 'hai']
