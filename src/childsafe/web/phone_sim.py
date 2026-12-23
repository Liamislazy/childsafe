"""A simulated phone for testing the alerts to parents: no phone, no Render, no internet.

It runs the real service, page and service worker of services/notify. Two things are replaced, because
a laptop does not have them: the push service (Google's, for Chrome) and the phone. The fake push
service checks what a real one checks (the VAPID signature, a known subscription, the time to live), and
the phone decrypts the message with its own key, so a mistake in the encryption shows up here too.

What it cannot show: how long Google takes, battery saving, and how a phone's maker displays and buzzes.
Those need a real phone (docs/phone_alerts.md).
"""
from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import os
import threading
import time
from pathlib import Path

import http_ece
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.hazmat.primitives.asymmetric.utils import encode_dss_signature
from fastapi import HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel
from requests import Response

from childsafe.config import ROOT
from childsafe.notify import PhoneNotifier

SERVICE = ROOT / 'services' / 'notify'
STATE = ROOT / 'outputs' / 'phone_sim'           # git-ignored; never the real phones' folder
PAGE = Path(__file__).parent / 'static' / 'phone_sim.html'
HOST = 'https://phone-sim.invalid/'              # .invalid never resolves: such a push cannot leave this machine
PHONES = 4


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b'=').decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + '=' * (-len(text) % 4))


def saved_keys(path: Path = STATE / 'keys.json') -> dict:
    """Kept between runs: a real browser paired with this service stays paired only with the same key."""
    if path.is_file():
        return json.loads(path.read_text(encoding='utf-8'))
    spec = importlib.util.spec_from_file_location('make_vapid_keys', ROOT / 'scripts' / 'make_vapid_keys.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(module.make_keys()), encoding='utf-8')
    return json.loads(path.read_text(encoding='utf-8'))


class SimPhone:
    """One phone: its push subscription, and the messages the push service holds for it."""

    def __init__(self, number: int):
        self.number, self.online, self.delay_s = number, True, 0.
        self.server_key, self.waiting, self.lock = '', [], threading.Lock()
        self.screen = 0            # counts the pages opened as this phone; only the newest one gets messages

    def subscribe(self, server_key: str) -> dict:
        """What the browser's pushManager.subscribe() returns. A new key pair, as in a browser."""
        self.key, self.auth, self.server_key = ec.generate_private_key(ec.SECP256R1()), os.urandom(16), server_key
        public = self.key.public_key().public_bytes(serialization.Encoding.X962, serialization.PublicFormat.UncompressedPoint)
        return self.subscription(public)

    def subscription(self, public: bytes) -> dict:
        self.last = {'endpoint': f'{HOST}{self.number}', 'keys': {'p256dh': _b64(public), 'auth': _b64(self.auth)}}
        return self.last

    def accept(self, data: bytes, headers: dict, now: float | None = None) -> int:
        """The push service's answer to one message: an HTTP status."""
        now = time.time() if now is None else now
        headers = {k.lower(): str(v) for k, v in headers.items()}
        if not self.server_key:
            return 410
        if not vapid_ok(headers.get('authorization', ''), self.server_key, now):
            return 403
        if 'ttl' not in headers:
            return 400
        with self.lock:
            self.waiting.append((now, now + self.delay_s, now + float(headers['ttl']), bytes(data)))
        return 201

    def receive(self, now: float | None = None) -> list[dict]:
        """Messages that reach the phone now, decrypted. Those past their time to live are gone for good."""
        now = time.time() if now is None else now
        with self.lock:
            if not self.online:
                return []
            due = [m for m in self.waiting if m[1] <= now]
            self.waiting = [m for m in self.waiting if m[1] > now]
        return [{'bytes': len(data), 'held_s': round(now - sent, 2), 'expired': now > expires,
                 'payload': None if now > expires else
                 json.loads(http_ece.decrypt(data, private_key=self.key, auth_secret=self.auth, version='aes128gcm'))}
                for sent, _, expires, data in due]


def vapid_ok(header: str, server_key: str, now: float) -> bool:
    """RFC 8292: a token signed by the key the phone subscribed with, for this host, valid at most 24 h."""
    try:
        parts = dict(p.strip().split('=', 1) for p in header.removeprefix('vapid ').split(','))
        signed, signature = parts['t'].rsplit('.', 1)
        claims, raw = json.loads(_unb64(signed.split('.')[1])), _unb64(signature)
        key = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), _unb64(server_key))
        key.verify(encode_dss_signature(int.from_bytes(raw[:32], 'big'), int.from_bytes(raw[32:], 'big')),
                   signed.encode(), ec.ECDSA(hashes.SHA256()))
        return (_unb64(parts['k']) == _unb64(server_key) and claims['aud'] == HOST.rstrip('/')
                and now < claims['exp'] <= now + 24 * 3600 + 60 and claims['sub'].startswith(('mailto:', 'https://')))
    except (KeyError, ValueError, IndexError, InvalidSignature):
        return False


class SimPush:
    """Stands in for the network session of pywebpush."""

    def __init__(self, phones: dict[int, SimPhone]):
        self.phones = phones

    def post(self, endpoint, data=None, headers=None, timeout=None, **_):
        reply = Response()
        reply.status_code = self.phones[int(endpoint.removeprefix(HOST))].accept(data, headers or {})
        reply._content, reply.reason = b'', 'simulated push service'
        return reply


def forget_simulated(path: Path = STATE / 'subscriptions.json'):
    """The simulated phones lose their keys when this program ends; real browsers keep theirs."""
    if path.is_file():
        kept = [s for s in json.loads(path.read_text(encoding='utf-8')) if not s['endpoint'].startswith(HOST)]
        path.write_text(json.dumps(kept), encoding='utf-8')


def load_service(keys: dict):
    os.environ.update(keys, VAPID_SUBJECT='https://localhost')
    spec = importlib.util.spec_from_file_location('childsafe_notify_service', SERVICE / 'app.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Laptop:
    """Plays the demo when it is not running: the same PhoneNotifier, with invented frames."""

    def __init__(self, url: str, token: str):
        self.url, self.token, self.notifier, self.frames = url, token, None, False

    def act(self, action: str):
        if self.notifier is None:
            self.notifier = PhoneNotifier(self.url, self.token, store=STATE / 'subscriptions.json')
            threading.Thread(target=self._camera, daemon=True, name='sim-camera').start()
        if action in ('danger', 'caution'):
            level, name, text = (2, 'NGUY HIỂM', 'Dao gần miệng') if action == 'danger' else (1, 'CHÚ Ý', 'Vật nhỏ trên tay')
            self.notifier.send(level, 'ChildSafe: ' + name, f'{text} · {time.strftime("%H:%M:%S")}', remind=level == 2)
        elif action == 'on':
            self.frames = True
        elif action == 'off':
            self.frames = False
            self.notifier.camera_off()
        else:                      # 'crash': frames stop and nobody says goodbye
            self.frames = False

    def _camera(self):
        while True:
            if self.frames:
                self.notifier.frame()
            time.sleep(.5)


class Subscribe(BaseModel):
    key: str


class Network(BaseModel):
    online: bool
    delay_s: float = 0.


def create_sim(port: int, with_laptop: bool = True, keys: dict | None = None):
    """The real service with the simulated phones added under /sim. Returns (service module, phones)."""
    keys = keys or saved_keys()
    forget_simulated()
    service = load_service(keys)
    app, phones = service.app, {n: SimPhone(n) for n in range(1, PHONES + 1)}
    laptop = Laptop(f'http://127.0.0.1:{port}', keys['ALERT_TOKEN']) if with_laptop else None
    real_webpush, session = service.webpush, SimPush(phones)

    def webpush(subscription_info, **kw):
        # A real browser paired with this service is still reached through its real push service.
        if subscription_info['endpoint'].startswith(HOST):
            kw['requests_session'] = session
        return real_webpush(subscription_info=subscription_info, **kw)
    service.webpush = webpush

    def phone(number: int) -> SimPhone:
        if number not in phones:
            raise HTTPException(404, 'no such phone')
        return phones[number]

    @app.get('/sim')
    def sim_page():
        return FileResponse(PAGE, headers=service.NO_CACHE)

    @app.get('/sim/app')
    def sim_app():
        """The real page; its first script line borrows the phone's push and notification functions."""
        html = (SERVICE / 'index.html').read_text(encoding='utf-8')
        return HTMLResponse(html.replace('<script>', '<script>parent.simPhone.lend(window);</script>\n<script>', 1),
                            headers=service.NO_CACHE)

    @app.get('/sim/phone/{number}')
    def sim_state(number: int):
        p = phone(number)
        return {'code': keys['MONITOR_CODE'], 'laptop': with_laptop, 'online': p.online, 'delay_s': p.delay_s,
                'subscription': p.last if p.server_key else None, 'lost_s': service.LOST_S, 'phones': PHONES,
                'remind_s': PhoneNotifier.REMIND_S}

    @app.post('/sim/phone/{number}/subscribe')
    def sim_subscribe(number: int, body: Subscribe):
        return phone(number).subscribe(body.key)

    @app.post('/sim/phone/{number}/unsubscribe')
    def sim_unsubscribe(number: int):
        phone(number).server_key = ''
        return {'ok': True}

    @app.post('/sim/phone/{number}/network')
    def sim_network(number: int, body: Network):
        p = phone(number)
        p.online, p.delay_s = body.online, min(max(body.delay_s, 0.), 60.)
        return {'ok': True}

    @app.get('/sim/phone/{number}/stream')
    async def sim_stream(number: int, request: Request):
        p = phone(number)
        p.screen += 1
        mine = p.screen

        async def messages():
            quiet = 0
            yield ': connected\n\n'
            while p.screen == mine and not await request.is_disconnected():
                for message in p.receive():
                    yield 'data: ' + json.dumps(message, ensure_ascii=False) + '\n\n'
                await asyncio.sleep(.05)
                quiet += 1
                if quiet % 100 == 0:
                    yield ': still here\n\n'
            if p.screen != mine:             # two tabs of one phone would each get half of the messages
                yield 'event: replaced\ndata: 1\n\n'
        return StreamingResponse(messages(), media_type='text/event-stream', headers=service.NO_CACHE)

    @app.post('/sim/laptop/{action}')
    def sim_laptop(action: str):
        if laptop is None or action not in ('danger', 'caution', 'on', 'off', 'crash'):
            raise HTTPException(404, 'no such action')
        laptop.act(action)
        return {'ok': True}
    return service, phones


def hurry(service):
    """Shorter waits, to watch a reminder or a lost connection without waiting a minute."""
    service.LOST_S, service.CHECK_S = 12., 1.
    PhoneNotifier.HEARTBEAT_S, PhoneNotifier.REMIND_S = 3., 10.


def start_in_background(port: int, fast: bool = False) -> tuple[str, str]:
    """For the demo: serve the simulated phone from a thread. Returns the service's (url, token)."""
    import uvicorn
    keys = saved_keys()
    service, _ = create_sim(port, with_laptop=False, keys=keys)
    if fast:
        hurry(service)
    server = uvicorn.Server(uvicorn.Config(service.app, host='127.0.0.1', port=port, log_level='warning'))
    thread = threading.Thread(target=server.run, daemon=True, name='phone-sim')
    thread.start()
    end = time.monotonic() + 15
    while not server.started:
        if time.monotonic() > end or not thread.is_alive():
            raise SystemExit(f'The simulated phone could not start on port {port}: is another one running?')
        time.sleep(.05)
    return f'http://127.0.0.1:{port}', keys['ALERT_TOKEN']
