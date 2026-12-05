"""Keyboard-simulated alerts for the classroom demo: labelled, phone copy only, no session data."""
from types import SimpleNamespace

from fastapi.testclient import TestClient

from childsafe.alerts.processor import CAUTION, DANGER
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
    assert sorted(s['key'] for s in scenes.values()) == ['E', 'Q', 'R', 'T', 'W']
    assert scenes['knife_hand']['level'] == DANGER and scenes['food_mouth']['level'] == CAUTION
    for sid, scene in scenes.items():
        assert scene['reason'] == REASONS[SCENES[sid]['reason']]   # same text as a real alert
        assert scene['level_name'] in ('caution', 'danger') and scene['caregiver_action']


def test_phone_copy_is_labelled_throttled_and_leaves_real_alerts_alone():
    sent, real = [], []
    demo = runtime('empty')
    demo.notifier = SimpleNamespace(send=lambda *a: sent.append(a), alert=lambda *a: real.append(a),
                                    status={'last_error': ''}, url='https://x', close=lambda: None)
    client = TestClient(create_app(demo))
    try:
        assert client.post('/api/demo/alert', params={'scene': 'nope'}).status_code == 422
        assert client.post('/api/demo/alert', params={'scene': 'knife_hand'}).json() == {'phone': 'queued'}
        again = client.post('/api/demo/alert', params={'scene': 'knife_mouth'}).json()
        assert again['phone'] == 'throttled' and again['retry_s'] > 0
    finally:
        demo.close()
    assert len(sent) == 1 and sent[0][0] == DANGER and sent[0][1] == 'ChildSafe: NGUY HIỂM'
    assert 'dao' in sent[0][2].lower()
    assert real == [] and demo.rows == [] and not hasattr(demo, 'phone_level')


def test_food_scene_stays_off_phones_like_a_real_food_alert():
    sent = []
    demo = runtime('empty')
    demo.notifier = SimpleNamespace(send=lambda *a: sent.append(a), status={'last_error': ''}, url='https://x', close=lambda: None)
    try:
        client = TestClient(create_app(demo))
        assert client.get('/api/info').json()['demo_scenes']['food_mouth']['food'] == 'chuối'
        assert client.post('/api/demo/alert', params={'scene': 'food_mouth'}).json() == {'phone': 'food'}
    finally:
        demo.close()
    assert sent == []


def test_without_phone_alerts_the_simulation_stays_on_screen():
    demo = runtime('empty')
    try:
        assert TestClient(create_app(demo)).post('/api/demo/alert', params={'scene': 'unknown_mouth'}).json() == {'phone': 'off'}
    finally:
        demo.close()
