"""ChildSafe phone alerts, deployed on Render (render.yaml).

The laptop demo posts alert events here: level, reason and time, never images. This service sends
them as Web Push notifications to phones that opened the page and allowed notifications.

The phone answers back: /api/seen when a notification is on its screen, /api/ack when the caregiver
taps "Tôi đang tới". The laptop reads both and reminds when nobody answers. While the camera runs the
laptop sends a heartbeat; when it stops without a goodbye, the phones are told, because silence from
a broken laptop would look the same as "nothing is wrong".

State is in memory. Render's free instance sleeps after about 15 minutes without requests and then
forgets the subscriptions, so the laptop pings while the demo runs and restores a saved copy
(src/childsafe/notify.py).

Environment: VAPID_PUBLIC_KEY and VAPID_PRIVATE_KEY (scripts/make_vapid_keys.py), ALERT_TOKEN
(the laptop's secret), MONITOR_CODE (typed once on each phone), VAPID_SUBJECT (optional contact
URL; defaults to the service URL).
"""
from __future__ import annotations

import hmac
import json
import os
import secrets
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel
from pywebpush import WebPushException, webpush
from requests import RequestException

HERE = Path(__file__).parent
NO_CACHE = {'Cache-Control': 'no-store'}
LOST_S = 60.     # no heartbeat for this long while watching: tell the phones (the laptop sends one every 15 s)
CHECK_S = 5.
lock = threading.Lock()
subscriptions: dict[str, dict] = {}   # push endpoint -> subscription
events: deque = deque(maxlen=20)
# state: 'off' (camera off), 'on' (watching) or 'lost' (was watching, then went silent)
watch = dict(state='off', t=0., subject='')
# Where the phone being paired stands, so the laptop can say what to press next.
STEPS = ('opened', 'asking', 'blocked', 'unsupported', 'trying', 'failed')      # 'done' is set here, when the test arrived
pair = dict(step='', t=0.)
welcomes: deque = deque(maxlen=20)    # ids of test notifications sent while pairing


@asynccontextmanager
async def _lifespan(_app):
    stop = threading.Event()

    def loop():
        while not stop.wait(CHECK_S):
            try:
                check_watch()
            except Exception as error:      # one failed push must not end the watchdog
                print('watchdog:', type(error).__name__, flush=True)
    threading.Thread(target=loop, daemon=True, name='watchdog').start()
    yield
    stop.set()


app = FastAPI(title='ChildSafe phone alerts', lifespan=_lifespan)


class Subscribe(BaseModel):
    code: str
    subscription: dict
    welcome: bool = False      # send this phone a test notification


class Step(BaseModel):
    code: str
    step: str


class Code(BaseModel):
    code: str


class Alert(BaseModel):
    level: int
    title: str
    body: str


class EventId(BaseModel):
    id: str


class Heartbeat(BaseModel):
    watching: bool


class Restore(BaseModel):
    subscriptions: list[dict]


def _matches(given: str | None, env: str) -> bool:
    secret = os.environ.get(env, '')
    return bool(secret) and given is not None and hmac.compare_digest(given.encode(), secret.encode())


def _laptop(authorization: str | None):
    if not _matches((authorization or '').removeprefix('Bearer '), 'ALERT_TOKEN'):
        raise HTTPException(401, 'bad token')


def _phone(code: str):
    if not _matches(code, 'MONITOR_CODE'):
        raise HTTPException(401, 'Sai mã ghép đôi.')


def _valid(sub: dict) -> bool:
    keys = sub.get('keys') or {}
    return str(sub.get('endpoint', '')).startswith('https://') and bool(keys.get('p256dh')) and bool(keys.get('auth'))


def _subject(request: Request) -> str:
    return os.environ.get('VAPID_SUBJECT') or str(request.base_url).rstrip('/')


def _find(event_id: str) -> dict:
    """Call with the lock held. The id is random and only reaches paired phones and the laptop."""
    for event in events:
        if hmac.compare_digest(event['id'].encode(), event_id.encode()):
            return event
    raise HTTPException(404, 'unknown alert')


def push(payload: dict, subject: str, only: dict | None = None) -> int:
    """Send to every subscription, or to one; drop the ones the push service says are gone."""
    with lock:
        targets = [only] if only else list(subscriptions.values())
    sent, gone = 0, []
    for sub in targets:
        try:
            webpush(subscription_info=sub, data=json.dumps(payload, ensure_ascii=False),
                    vapid_private_key=os.environ['VAPID_PRIVATE_KEY'], vapid_claims={'sub': subject},
                    ttl=120, headers={'Urgency': 'high'}, timeout=10)
            sent += 1
        except WebPushException as error:
            if error.response is not None and error.response.status_code in (404, 410):
                gone.append(sub['endpoint'])
            else:
                print('push refused:', getattr(error.response, 'status_code', None), flush=True)
        except RequestException as error:       # one phone out of reach must not stop the others
            print('push failed:', type(error).__name__, flush=True)
    with lock:
        for endpoint in gone:
            subscriptions.pop(endpoint, None)
    return sent


def _clock(t: float) -> str:
    return time.strftime('%H:%M', time.gmtime(t + 7 * 3600))      # Vietnam time; Render runs in UTC


def check_watch(now: float | None = None) -> bool:
    """Tell the phones once when a watching laptop went silent."""
    now = time.time() if now is None else now
    with lock:
        if watch['state'] != 'on' or now - watch['t'] < LOST_S:
            return False
        watch['state'] = 'lost'
        last, subject = watch['t'], watch['subject']
    push({'level': 1, 'kind': 'watch', 'title': 'ChildSafe: MẤT LIÊN LẠC', 't': now,
          'body': f'Máy tính ngừng gửi tín hiệu từ {_clock(last)}. Hiện không ai trông bé qua camera, hãy tới xem.'}, subject)
    return True


@app.get('/')
def page():
    return FileResponse(HERE / 'index.html', headers=NO_CACHE)


@app.get('/sw.js')
def service_worker():
    return FileResponse(HERE / 'sw.js', media_type='text/javascript', headers=NO_CACHE)


@app.get('/api/health')
def health():
    with lock:
        return {'ok': True, 'subscribers': len(subscriptions)}


@app.get('/api/vapid')
def vapid():
    return {'public_key': os.environ.get('VAPID_PUBLIC_KEY', '')}


@app.post('/api/subscribe')
def subscribe(body: Subscribe, request: Request):
    _phone(body.code)
    if not _valid(body.subscription):
        raise HTTPException(422, 'invalid subscription')
    with lock:
        subscriptions[body.subscription['endpoint']] = body.subscription
        count = len(subscriptions)
    sent = None
    if body.welcome:
        welcome = secrets.token_urlsafe(12)
        with lock:
            welcomes.append(welcome)
        sent = push({'id': welcome, 'level': 0, 'kind': 'welcome', 'title': 'ChildSafe: đã liên kết xong',
                     'body': 'Khi bé gặp nguy hiểm, điện thoại sẽ rung và báo như thế này.', 't': time.time()},
                    _subject(request), only=body.subscription)
    return {'subscribers': count, 'sent': sent}


@app.post('/api/pairing/step')
def pairing_step(body: Step):
    _phone(body.code)
    if body.step not in STEPS:
        raise HTTPException(422, 'unknown step')
    with lock:
        pair.update(step=body.step, t=time.time())
    return {'ok': True}


@app.post('/api/test')
def test(body: Code, request: Request):
    _phone(body.code)
    return {'sent': push({'level': 0, 'title': 'ChildSafe: thử thông báo',
                          'body': 'Điện thoại này sẽ nhận cảnh báo NGUY HIỂM và CHÚ Ý.'}, _subject(request))}


@app.get('/api/events')
def recent(code: str):
    _phone(code)
    with lock:
        return JSONResponse({'events': list(events)[::-1], 'subscribers': len(subscriptions),
                             'watch': {'state': watch['state'], 't': watch['t']}}, headers=NO_CACHE)


@app.post('/api/seen')
def seen(body: EventId):
    """The phone's service worker calls this after it showed the notification."""
    with lock:
        if body.id in welcomes:
            pair.update(step='done', t=time.time())
            return {'ok': True}
        event = _find(body.id)
        if event['seen_after_s'] is None:
            event['seen_after_s'] = round(time.time() - event['t'], 2)
        return {'ok': True}


@app.post('/api/ack')
def ack(body: EventId, request: Request):
    """The caregiver answered. The other phones are told quietly that someone is on the way."""
    with lock:
        event = _find(body.id)
        first = event['acked_after_s'] is None
        # "On my way" answers everything up to this alert, including the ones it reminded about.
        for earlier in events:
            if earlier['t'] <= event['t'] and earlier['acked_after_s'] is None:
                earlier['acked_after_s'] = round(time.time() - earlier['t'], 2)
        others = len(subscriptions) > 1
    if first and others:
        push({'level': event['level'], 'kind': 'answered', 'title': 'ChildSafe: đã có người trả lời',
              'body': 'Một người đã bấm “Tôi đang tới”.', 't': time.time()}, _subject(request))
    return {'ok': True}


@app.post('/api/alert')
def alert(body: Alert, request: Request, authorization: str | None = Header(None)):
    _laptop(authorization)
    payload = dict(id=secrets.token_urlsafe(12), level=body.level, title=body.title[:80], body=body.body[:200],
                   t=time.time())
    with lock:
        events.append(dict(payload, seen_after_s=None, acked_after_s=None))
    sent = push(payload, _subject(request))
    with lock:
        return {'sent': sent, 'subscribers': len(subscriptions), 'id': payload['id'],
                'took_s': round(time.time() - payload['t'], 2)}


@app.get('/api/alert/{event_id}')
def alert_state(event_id: str, authorization: str | None = Header(None)):
    """What happened to one alert, for the laptop. Seconds since this service received it."""
    _laptop(authorization)
    with lock:
        event = _find(event_id)
        return {'seen_after_s': event['seen_after_s'], 'acked_after_s': event['acked_after_s']}


@app.post('/api/heartbeat')
def heartbeat(body: Heartbeat, request: Request, authorization: str | None = Header(None)):
    _laptop(authorization)
    subject, now = _subject(request), time.time()
    with lock:
        before = watch['state']
        watch.update(state='on' if body.watching else 'off', t=now, subject=subject)
    note = None
    if body.watching and before == 'lost':
        note = ('ChildSafe: đã kết nối lại', f'Máy tính lại đang trông bé từ {_clock(now)}.')
    elif not body.watching and before != 'off':
        note = ('ChildSafe: đã tắt camera', f'Máy tính ngừng trông bé lúc {_clock(now)}.')
    if note:
        push({'level': 0, 'kind': 'watch', 'title': note[0], 'body': note[1], 't': now}, subject)
    return {'state': watch['state']}


@app.get('/api/pairing')
def pairing(authorization: str | None = Header(None)):
    """The laptop shows MONITOR_CODE as a QR code, so phones never type it."""
    _laptop(authorization)
    with lock:
        # A phone that dropped out while trying reports nothing more: do not wait for it for minutes.
        fresh = time.time() - pair['t'] < (30 if pair['step'] == 'trying' else 180)
        return {'code': os.environ.get('MONITOR_CODE', ''), 'step': pair['step'] if fresh else ''}


@app.get('/api/subscriptions')
def backup(authorization: str | None = Header(None)):
    _laptop(authorization)
    with lock:
        return {'subscriptions': list(subscriptions.values())}


@app.post('/api/restore')
def restore(body: Restore, authorization: str | None = Header(None)):
    _laptop(authorization)
    with lock:
        for sub in body.subscriptions:
            if _valid(sub):
                subscriptions.setdefault(sub['endpoint'], sub)
        return {'subscribers': len(subscriptions)}
