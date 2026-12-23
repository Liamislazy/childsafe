"""Run with the service's own venv: .venv-notify/Scripts/python -m pytest services/notify/test_app.py"""
import importlib.util
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

SPEC = importlib.util.spec_from_file_location('notify_app', Path(__file__).with_name('app.py'))
SUB = {'endpoint': 'https://push.example/abc', 'keys': {'p256dh': 'k', 'auth': 'a'}}
AUTH = {'Authorization': 'Bearer laptop-secret'}


@pytest.fixture
def service(monkeypatch):
    for key, value in dict(VAPID_PUBLIC_KEY='pub', VAPID_PRIVATE_KEY='priv', ALERT_TOKEN='laptop-secret',
                           MONITOR_CODE='abc123').items():
        monkeypatch.setenv(key, value)
    module = importlib.util.module_from_spec(SPEC)
    SPEC.loader.exec_module(module)
    sent = []
    monkeypatch.setattr(module, 'webpush', lambda **kw: sent.append(kw))
    return module, TestClient(module.app), sent


def test_phone_subscribes_with_code_and_laptop_alert_is_pushed(service):
    module, client, sent = service
    assert client.post('/api/subscribe', json={'code': 'wrong', 'subscription': SUB}).status_code == 401
    assert client.post('/api/subscribe', json={'code': 'abc123', 'subscription': {'endpoint': 'http://x'}}).status_code == 422
    assert client.post('/api/subscribe', json={'code': 'abc123', 'subscription': SUB}).json()['subscribers'] == 1
    alert = {'level': 2, 'title': 'ChildSafe: NGUY HIỂM', 'body': 'Đang cầm dao'}
    assert client.post('/api/alert', json=alert).status_code == 401
    assert client.post('/api/alert', json=alert, headers={'Authorization': 'Bearer nope'}).status_code == 401
    out = client.post('/api/alert', json=alert, headers=AUTH).json()
    assert (out['sent'], out['subscribers']) == (1, 1) and len(out['id']) >= 12
    assert sent[0]['subscription_info'] == SUB and 'Đang cầm dao' in sent[0]['data']
    assert client.get('/api/events', params={'code': 'abc123'}).json()['events'][0]['level'] == 2
    assert client.get('/api/vapid').json() == {'public_key': 'pub'}


def test_gone_subscription_is_dropped_and_laptop_can_restore(service, monkeypatch):
    module, client, _ = service
    client.post('/api/subscribe', json={'code': 'abc123', 'subscription': SUB})
    assert client.get('/api/subscriptions', headers=AUTH).json() == {'subscriptions': [SUB]}

    class Gone:
        status_code = 410

    def expired(**kw):
        raise module.WebPushException('gone', response=Gone())
    monkeypatch.setattr(module, 'webpush', expired)
    out = client.post('/api/alert', json={'level': 2, 'title': 't', 'body': 'b'}, headers=AUTH).json()
    assert (out['sent'], out['subscribers']) == (0, 0)
    assert client.post('/api/restore', json={'subscriptions': [SUB, {'endpoint': 'bad'}]}).status_code == 401
    assert client.post('/api/restore', json={'subscriptions': [SUB, {'endpoint': 'bad'}]}, headers=AUTH).json() == {'subscribers': 1}


def test_laptop_reads_pairing_code_for_its_qr(service):
    _, client, _ = service
    assert client.get('/api/pairing').status_code == 401
    assert client.get('/api/pairing', headers=AUTH).json() == {'code': 'abc123', 'step': ''}


def test_page_and_service_worker_are_served(service):
    _, client, _ = service
    assert 'Bật báo động' in client.get('/').text
    assert "addEventListener('push'" in client.get('/sw.js').text
    assert client.get('/api/health').json() == {'ok': True, 'subscribers': 0}


def payloads(sent):
    return [json.loads(kw['data']) for kw in sent]


def test_phone_reports_seen_and_caregiver_answer_to_the_laptop(service):
    _, client, sent = service
    client.post('/api/subscribe', json={'code': 'abc123', 'subscription': SUB})
    out = client.post('/api/alert', json={'level': 2, 'title': 't', 'body': 'b'}, headers=AUTH).json()
    assert payloads(sent)[0]['id'] == out['id']
    state = '/api/alert/' + out['id']
    assert client.get(state).status_code == 401
    assert client.get(state, headers=AUTH).json() == {'seen_after_s': None, 'acked_after_s': None}
    assert client.post('/api/seen', json={'id': out['id']}).status_code == 200
    first = client.get(state, headers=AUTH).json()
    assert first['seen_after_s'] >= 0 and first['acked_after_s'] is None
    assert client.post('/api/ack', json={'id': out['id']}).status_code == 200
    assert client.get(state, headers=AUTH).json()['acked_after_s'] >= 0
    assert client.post('/api/ack', json={'id': 'guess'}).status_code == 404
    assert len(sent) == 1       # one phone only: nobody else to tell


def test_other_phones_hear_once_that_someone_answered(service):
    _, client, sent = service
    for name in 'ab':
        client.post('/api/subscribe', json={'code': 'abc123', 'subscription': dict(SUB, endpoint='https://push.example/' + name)})
    alert = client.post('/api/alert', json={'level': 2, 'title': 't', 'body': 'b'}, headers=AUTH).json()['id']
    for _ in range(2):
        client.post('/api/ack', json={'id': alert})
    assert [p.get('kind') for p in payloads(sent)] == [None, None, 'answered', 'answered']


def test_phones_are_told_once_when_a_watching_laptop_goes_silent(service):
    module, client, sent = service
    client.post('/api/subscribe', json={'code': 'abc123', 'subscription': SUB})
    assert client.post('/api/heartbeat', json={'watching': True}).status_code == 401
    client.post('/api/heartbeat', json={'watching': True}, headers=AUTH)
    last = module.watch['t']
    assert not module.check_watch(last + module.LOST_S - 1) and not sent
    assert module.check_watch(last + module.LOST_S) and not module.check_watch(last + 999)
    assert [p['title'] for p in payloads(sent)] == ['ChildSafe: MẤT LIÊN LẠC'] and payloads(sent)[0]['level'] == 1
    client.post('/api/heartbeat', json={'watching': True}, headers=AUTH)
    client.post('/api/heartbeat', json={'watching': True}, headers=AUTH)
    assert [p['title'] for p in payloads(sent)][1:] == ['ChildSafe: đã kết nối lại']


def test_turning_the_camera_off_is_not_reported_as_a_failure(service):
    module, client, sent = service
    client.post('/api/subscribe', json={'code': 'abc123', 'subscription': SUB})
    client.post('/api/heartbeat', json={'watching': False}, headers=AUTH)
    assert not sent                 # it was already off
    client.post('/api/heartbeat', json={'watching': True}, headers=AUTH)
    client.post('/api/heartbeat', json={'watching': False}, headers=AUTH)
    assert not module.check_watch(module.watch['t'] + 999)
    assert [p['title'] for p in payloads(sent)] == ['ChildSafe: đã tắt camera'] and payloads(sent)[0]['level'] == 0
    assert client.get('/api/events', params={'code': 'abc123'}).json()['watch']['state'] == 'off'


def test_one_unreachable_phone_does_not_stop_the_others(service, monkeypatch):
    module, client, _ = service
    for name in 'ab':
        client.post('/api/subscribe', json={'code': 'abc123', 'subscription': dict(SUB, endpoint='https://push.example/' + name)})
    reached = []

    def flaky(**kw):
        if kw['subscription_info']['endpoint'].endswith('a'):
            raise module.RequestException('no route')
        reached.append(kw)
    monkeypatch.setattr(module, 'webpush', flaky)
    out = client.post('/api/alert', json={'level': 2, 'title': 't', 'body': 'b'}, headers=AUTH).json()
    assert (out['sent'], out['subscribers'], len(reached)) == (1, 2, 1)


def test_answering_a_reminder_also_answers_the_first_alert(service):
    _, client, _ = service
    client.post('/api/subscribe', json={'code': 'abc123', 'subscription': SUB})
    ids = [client.post('/api/alert', json={'level': 2, 'title': 't', 'body': 'b'}, headers=AUTH).json()['id'] for _ in range(2)]
    client.post('/api/ack', json={'id': ids[1]})
    assert all(client.get('/api/alert/' + i, headers=AUTH).json()['acked_after_s'] is not None for i in ids)


def test_laptop_follows_the_pairing_until_the_test_notification_arrived(service):
    _, client, sent = service
    step = lambda: client.get('/api/pairing', headers=AUTH).json()['step']
    tell = lambda name, code='abc123': client.post('/api/pairing/step', json={'code': code, 'step': name}).status_code
    assert (tell('opened', 'wrong'), tell('done'), step()) == (401, 422, '')      # a phone cannot claim it is done
    assert tell('asking') == 200 and step() == 'asking'
    other = dict(SUB, endpoint='https://push.example/other')
    client.post('/api/subscribe', json={'code': 'abc123', 'subscription': other})
    assert not sent                                    # an ordinary visit sends nothing
    assert client.post('/api/subscribe', json={'code': 'abc123', 'subscription': SUB, 'welcome': True}).json()['sent'] == 1
    assert [kw['subscription_info'] for kw in sent] == [SUB]        # only the phone being paired buzzes
    assert step() == 'asking'                          # accepted by the push service is not yet "it works"
    client.post('/api/seen', json={'id': payloads(sent)[0]['id']})
    assert step() == 'done'
    assert client.get('/api/events', params={'code': 'abc123'}).json()['events'] == []


def test_a_phone_that_dropped_out_while_trying_is_not_waited_for(service):
    module, client, _ = service
    client.post('/api/pairing/step', json={'code': 'abc123', 'step': 'trying'})
    module.pair['t'] -= 31
    assert client.get('/api/pairing', headers=AUTH).json()['step'] == ''
