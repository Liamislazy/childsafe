"""Keyboard-simulated alerts for the classroom demo: labelled, phone copy only, no session data."""
from types import SimpleNamespace

from fastapi.testclient import TestClient

from childsafe.alerts.processor import DANGER, NORMAL
from childsafe.web.app import create_app
from childsafe.web.labels import REASONS
from childsafe.web.simulation import SCENES
from test_web_runtime import runtime


def test_scenes_use_real_alert_texts_and_unique_keys():
    demo = runtime('empty')
    try:
        scenes = TestClient(create_app(demo)).get('/api/info').json()['demo_scenes']
    finally:
        demo.close()
    assert sorted(s['key'] for s in scenes.values()) == ['E', 'Q', 'T', 'W']
    assert scenes['knife_hand']['level'] == DANGER and scenes['food_mouth']['level'] == NORMAL
    for sid, scene in scenes.items():
        assert scene['reason'] == REASONS[SCENES[sid]['reason']]   # same text as a real alert
        assert scene['level_name'] in ('normal', 'caution', 'danger') and scene['caregiver_action']


def test_phone_copy_is_labelled_throttled_and_leaves_real_alerts_alone():
    sent, real = [], []
    demo = runtime('empty')
    demo.notifier = SimpleNamespace(send=lambda *a: sent.append(a), alert=lambda *a: real.append(a),
                                    status={'last_error': ''}, url='https://x', close=lambda: None)
    client = TestClient(create_app(demo))
    try:
        assert client.post('/api/demo/alert', params={'scene': 'nope'}).status_code == 422
        assert client.post('/api/demo/alert', params={'scene': 'knife_hand'}).json() == {'phone': 'queued'}
        again = client.post('/api/demo/alert', params={'scene': 'scissors_hand'}).json()
        assert again['phone'] == 'throttled' and again['retry_s'] > 0
    finally:
        demo.close()
    assert len(sent) == 1 and sent[0][0] == DANGER and sent[0][1] == 'ChildSafe: NGUY HIỂM'
    assert 'dao' in sent[0][2].lower()
    assert real == [] and demo.rows == [] and not hasattr(demo, 'phone_level')


def test_food_scene_reads_safe_and_stays_off_phones():
    sent = []
    demo = runtime('empty')
    demo.notifier = SimpleNamespace(send=lambda *a: sent.append(a), status={'last_error': ''}, url='https://x', close=lambda: None)
    try:
        client = TestClient(create_app(demo))
        food = client.get('/api/info').json()['demo_scenes']['food_mouth']
        assert food['food'] == 'chuối' and food['label'] == 'AN TOÀN'
        assert client.post('/api/demo/alert', params={'scene': 'food_mouth'}).json() == {'phone': 'safe'}
    finally:
        demo.close()
    assert sent == []


def test_without_phone_alerts_the_simulation_stays_on_screen():
    demo = runtime('empty')
    try:
        assert TestClient(create_app(demo)).post('/api/demo/alert', params={'scene': 'unknown_mouth'}).json() == {'phone': 'off'}
    finally:
        demo.close()


def test_a_lasting_caution_scene_escalates_on_the_phone_without_waiting_for_the_throttle():
    sent = []
    demo = runtime('empty')
    demo.notifier = SimpleNamespace(send=lambda *a: sent.append(a), status={'last_error': ''}, url='https://x', close=lambda: None)
    try:
        client = TestClient(create_app(demo))
        info = client.get('/api/info').json()
        assert info['caution_escalate_s'] == 5.
        assert info['demo_scenes']['unknown_mouth']['escalates'] and not info['demo_scenes']['knife_hand']['escalates']
        assert client.post('/api/demo/alert', params={'scene': 'unknown_mouth'}).json() == {'phone': 'queued'}
        assert client.post('/api/demo/alert', params={'scene': 'unknown_mouth', 'escalated': True}).json() == {'phone': 'urgent'}
        assert client.post('/api/demo/alert', params={'scene': 'knife_hand', 'escalated': True}).status_code == 422
    finally:
        demo.close()
    assert [s[0] for s in sent] == [1, DANGER] and 'kéo dài 5 giây' in sent[1][2]
