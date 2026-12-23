"""The simulated phone against the real service: real encryption and signatures, no network."""
import json
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest
import requests
import uvicorn

pytest.importorskip('pywebpush')
from fastapi.testclient import TestClient  # noqa: E402

from childsafe.web import phone_sim  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ALERT = {'level': 2, 'title': 'ChildSafe: NGUY HIỂM', 'body': 'Dao gần miệng · 10:00:00'}


@pytest.fixture
def sim(monkeypatch, tmp_path):
    for name in ('VAPID_PUBLIC_KEY', 'VAPID_PRIVATE_KEY', 'ALERT_TOKEN', 'MONITOR_CODE', 'VAPID_SUBJECT'):
        monkeypatch.setenv(name, '')         # restores the environment afterwards
    monkeypatch.setattr(phone_sim, 'STATE', tmp_path)
    keys = phone_sim.saved_keys(tmp_path / 'keys.json')
    monkeypatch.setattr(phone_sim, 'forget_simulated', lambda: None)
    service, phones = phone_sim.create_sim(8010, with_laptop=False, keys=keys)
    client = TestClient(service.app)

    def pair(number=1):
        sub = client.post(f'/sim/phone/{number}/subscribe', json={'key': client.get('/api/vapid').json()['public_key']}).json()
        assert client.post('/api/subscribe', json={'code': keys['MONITOR_CODE'], 'subscription': sub}).status_code == 200

    def alert():
        return client.post('/api/alert', json=ALERT, headers={'Authorization': 'Bearer ' + keys['ALERT_TOKEN']}).json()
    return client, phones, pair, alert


def test_alert_arrives_encrypted_and_only_the_phone_can_read_it(sim):
    _, phones, pair, alert = sim
    pair()
    out = alert()
    assert out['sent'] == 1
    held = phones[1].waiting[0][3]
    assert 'Dao'.encode() not in held and b'ChildSafe' not in held
    message, = phones[1].receive()
    assert message['payload']['id'] == out['id'] and message['payload']['body'] == ALERT['body']


def test_a_phone_without_network_gets_it_later_but_not_after_it_expired(sim):
    _, phones, pair, alert = sim
    pair()
    phones[1].online = False
    alert(); alert()
    sent = phones[1].waiting[0][0]
    assert phones[1].receive() == []
    phones[1].online = True
    phones[1].waiting[1] = (sent + 100, sent + 100, sent + 220, phones[1].waiting[1][3])
    first, second = phones[1].receive(now=sent + 121)        # the service gives alerts 120 s to live
    assert first['expired'] and first['payload'] is None
    assert second['payload']['level'] == 2


def test_unpaired_phone_is_forgotten_and_a_wrong_key_is_refused(sim):
    client, phones, pair, alert = sim
    pair(1); pair(2)
    client.post('/sim/phone/1/unsubscribe')
    assert (lambda out: (out['sent'], out['subscribers']))(alert()) == (1, 1)
    header = 'vapid t=a.b.c,k=x'
    assert phones[2].accept(b'', {'authorization': header, 'ttl': 1}) == 403
    assert client.get('/sim/phone/9').status_code == 404


def test_the_phone_shows_the_real_page(sim):
    client, *_ = sim
    page = client.get('/sim/app').text
    assert page.index('parent.simPhone.lend(window)') < page.index("'use strict'") and 'Tôi đang tới' in page
    assert 'simPhone' not in client.get('/').text


# The real service worker, run by Node with a pretend browser around it.
HARNESS = """
const code = require('fs').readFileSync(process.argv[1], 'utf8'), steps = [], handlers = {};
let online = true, status = 200;
const show = (title, o) => { steps.push(['show', title, o.tag, !!o.vibrate, o.silent, o.actions.length, o.body]); return Promise.resolve(); };
const self = {addEventListener: (t, h) => handlers[t] = h, registration: {showNotification: show}};
const clients = {matchAll: async () => [], openWindow: async p => steps.push(['open', p])};
const fetch = async (path, o) => { if (!online) throw new TypeError('offline'); steps.push([path, JSON.parse(o.body).id]); return {ok: status === 200, status}; };
new Function('self', 'clients', 'fetch', code)(self, clients, fetch);
const run = async (type, event) => { const w = []; handlers[type]({...event, waitUntil: p => w.push(p)}); await Promise.all(w); };
const push = data => run('push', {data: {json: () => data}});
const click = (action, data) => run('notificationclick', {action, notification: {data, close: () => steps.push(['close'])}});
(async () => {
  const alert = {id: 'a1', level: 2, title: 'T', body: 'B'};
  await push(alert); await click('ack', alert);
  online = false; await click('ack', alert); await click('ack', {...alert, body: 'Chưa gửi được câu trả lời, hãy bấm lại. B'});
  online = true; status = 404; await click('ack', alert); status = 200;
  await click('', alert);
  await push({level: 1, kind: 'watch', title: 'L', body: ''}); await push({level: 0, title: 'thử', body: ''});
  console.log(JSON.stringify(steps));
})();
"""


@pytest.mark.skipif(shutil.which('node') is None, reason='needs Node.js')
def test_service_worker_reports_seen_answers_and_never_loses_an_answer_silently():
    out = subprocess.run(['node', '-e', HARNESS, str(ROOT / 'services' / 'notify' / 'sw.js')],
                         capture_output=True, text=True, encoding='utf-8', timeout=30)
    assert out.returncode == 0, out.stderr
    steps = json.loads(out.stdout)
    danger = ['show', 'T', 'childsafe-danger', True, False, 1]
    again = 'Chưa gửi được câu trả lời, hãy bấm lại. B'
    assert steps[:4] == [[*danger, 'B'], ['/api/seen', 'a1'], ['close'], ['/api/ack', 'a1']]
    assert steps[4:8] == [['close'], [*danger, again], ['close'], [*danger, again]]      # offline: shown again, text not repeated
    assert steps[8:11][-1][1] == 'ChildSafe: cảnh báo đã cũ' and steps[8:11][-1][4] is True
    assert steps[11:13] == [['close'], ['open', '/']]
    lost, test = steps[13], steps[14]
    assert lost[2:6] == ['childsafe-watch', True, False, 0] and test[3] is True          # both buzz; neither asks for an answer


def test_two_tabs_of_one_phone_do_not_steal_each_others_messages(sim):
    """Over real HTTP: a forgotten tab used to take about half of the notifications."""
    client, _, pair, alert = sim
    server = uvicorn.Server(uvicorn.Config(client.app, host='127.0.0.1', port=0, log_level='error'))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    while not server.started:
        time.sleep(.02)
    url = f'http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}/sim/phone/1/stream'
    try:
        pair()
        with requests.get(url, stream=True, timeout=5) as old, requests.get(url, stream=True, timeout=5) as new:
            time.sleep(.3)
            ids = [alert()['id'] for _ in range(4) if not time.sleep(.12)]
            lines, got = new.iter_lines(), []
            while len(got) < 4:
                line = next(lines)
                if line.startswith(b'data: '):
                    got.append(json.loads(line[6:])['payload']['id'])
            assert got == ids
            assert b'event: replaced' in list(old.iter_lines())       # told to step aside, then closed
    finally:
        server.should_exit = True
        thread.join(5)
