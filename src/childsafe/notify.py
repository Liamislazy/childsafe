"""Forward alerts to the phone-alert service (services/notify on Render): level, reason, time only.

Never images. Sending runs on its own thread with a small queue, so a slow network never delays
the camera loop. While the demo runs it pings the service every keepalive_s (under Render's
15-minute idle sleep) and keeps a local copy of the phone subscriptions, restoring them if the
service restarted and forgot them.

The phone answers: the service says when a notification was on its screen and when the caregiver tapped
"Tôi đang tới". A real DANGER nobody answers is sent again (REMIND_S, at most REMINDERS times). While frames
arrive a heartbeat goes out, so the service can tell the phones when this machine goes silent.
Each finished alert adds a row to delivery.csv (times and level only) for measuring the real delay.
"""
from __future__ import annotations

import csv
import json
import queue
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

from childsafe.config import ROOT

STORE = ROOT / 'outputs' / 'phone_alerts' / 'subscriptions.json'   # outputs/ is git-ignored
# Service URL and ALERT_TOKEN remembered on this machine (web_demo.py --remember-phone), so later
# runs need no environment variable or flag. Git-ignored; holds a secret, never print it.
SETTINGS = ROOT / 'outputs' / 'phone_alerts' / 'settings.json'
LOG_FIELDS = ['sent_at', 'level', 'upload_s', 'seen_after_s', 'acked_after_s', 'reminders']


def load_settings(path: Path = SETTINGS) -> tuple[str, str]:
    """(url, token) remembered on this machine, or ('', '') when none or unreadable."""
    try:
        data = json.loads(Path(path).read_text(encoding='utf-8'))
        return str(data.get('url', '')), str(data.get('token', ''))
    except (OSError, ValueError, AttributeError):
        return '', ''


def save_settings(url: str, token: str, path: Path = SETTINGS) -> Path:
    if not url.startswith('https://') or not token:
        raise ValueError('need an https service URL and a token')
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({'url': url.rstrip('/'), 'token': token}), encoding='utf-8')
    return path


def _describe(error: Exception) -> str:
    """Short reason for the demo's status line; a wrong token is the usual setup mistake."""
    if isinstance(error, urllib.error.HTTPError):
        return 'HTTP 401: CHILDSAFE_NOTIFY_TOKEN khác ALERT_TOKEN' if error.code == 401 else f'HTTP {error.code}'
    return type(error).__name__


class PhoneNotifier:
    # Quiet time per level. In a webcam test one person got five track IDs in 39 s and each new ID
    # started a fresh DANGER event, so the phone buzzed again seconds later for the same knife.
    REPEAT_S = {2: 20., 1: 60.}
    REMIND_S, REMINDERS = 30., 2       # provisional: chosen by hand, never tested with caregivers
    FOLLOW_S, POLL_S = 180., 1.5       # how long and how often to ask what happened to the newest alert
    HEARTBEAT_S = 15.                  # the service calls the laptop lost after 60 s without one
    RETRY_S = (2., 5., 10.)            # an alert that could not be sent is tried again after these waits

    def __init__(self, url: str, token: str, store: Path = STORE, keepalive_s: float = 600., timeout_s: float = 15.):
        if not url.startswith('https://') and not url.startswith('http://127.0.0.1'):
            raise ValueError('phone alerts need an https:// service URL')
        self.url, self.token, self.store = url.rstrip('/'), token, Path(store)
        self.keepalive_s, self.timeout_s = keepalive_s, timeout_s
        self._last_sent = {}               # level -> time of the last alert at that level
        self.pairing_code = ''             # MONITOR_CODE from the service, for the pairing QR
        self.pairing_step = ''             # where the phone being paired stands ('opened', 'asking', ... 'done')
        self._last_sync = 0.
        self.queue: queue.Queue = queue.Queue(maxsize=20)
        self.status = dict(sent=0, subscribers=None, last_error='', last_sent_t=None)
        self._follow = None                # the newest alert still waiting for an answer
        self._lock = threading.Lock()
        self._frame_t = None               # last processed camera frame; None while the camera is off
        self._link_down = False
        self._told_watching = False        # what the service was told last
        self._beat_t = self._retry_t = 0.
        self._stop = threading.Event()
        self._threads = [threading.Thread(target=self._sender, daemon=True, name='phone-alerts'),
                         threading.Thread(target=self._keepalive, daemon=True, name='phone-alerts-keepalive')]
        for thread in self._threads:
            thread.start()

    def alert(self, level: int, title: str, body: str, t: float | None = None) -> bool:
        """Send unless the phone heard this level recently; CAUTION also waits after a DANGER."""
        t = time.monotonic() if t is None else t
        recent = [self._last_sent.get(level)] + ([self._last_sent.get(2)] if level == 1 else [])
        if any(s is not None and t - s < self.REPEAT_S.get(level, 60.) for s in recent):
            return False
        self._last_sent[level] = t
        self.send(level, title, body, remind=level >= 2)
        return True

    def send(self, level: int, title: str, body: str, remind: bool = False):
        """Queue an alert; remind: send it again when nobody answers."""
        self._put(dict(level=int(level), title=title, body=body, remind=remind))

    def _put(self, item: dict):
        """When the queue is full the oldest waiting alert is dropped."""
        while True:
            try:
                self.queue.put_nowait(item)
                return
            except queue.Full:
                try:
                    self.queue.get_nowait()
                except queue.Empty:
                    pass

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        data = None if payload is None else json.dumps(payload).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={'Authorization': 'Bearer ' + self.token, 'Content-Type': 'application/json'})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            out = json.loads(resp.read() or b'{}')
        if self._link_down:              # only a background check had failed, and the service answers again
            self._link_down, self.status['last_error'] = False, ''
        return out

    def _sender(self):
        while not self._stop.is_set():
            try:
                item = self.queue.get(timeout=.5)
            except queue.Empty:
                continue
            alert = {k: item[k] for k in ('level', 'title', 'body')}       # nothing else leaves this machine
            for wait in (*self.RETRY_S, None):
                began = time.monotonic()
                try:
                    out = self._request('POST', '/api/alert', alert)
                    if not out.get('subscribers'):
                        self._sync()              # the service may have restarted: restore, then resend
                        out = self._request('POST', '/api/alert', alert)
                    self.status.update(sent=self.status['sent'] + out.get('sent', 0),
                                       subscribers=out.get('subscribers'), last_error='', last_sent_t=time.time())
                    self._start_following(item, out, time.monotonic() - began)
                    break
                except Exception as error:      # network/DNS/HTTP errors: report, keep the demo running
                    self._link_down, self.status['last_error'] = False, _describe(error)
                    refused = isinstance(error, urllib.error.HTTPError) and error.code < 500
                    # A wrong token stays wrong, and a newer alert matters more than this one.
                    if wait is None or refused or not self.queue.empty() or self._stop.wait(wait):
                        break

    def pairing_url(self) -> str:
        """Phone page URL with the pairing code after '#' (never sent to the server by browsers)."""
        return f'{self.url}/#code={self.pairing_code}' if self.pairing_code else ''

    def refresh(self, min_interval_s: float = 3.):
        """Sync now (the pairing dialog polls this) unless it ran within min_interval_s."""
        if time.monotonic() - self._last_sync < min_interval_s:
            return
        try:
            self._sync()
            self.status['last_error'] = ''
        except Exception as error:
            self.status['last_error'] = _describe(error)

    def _sync(self):
        """Back up the service's subscriptions locally, or restore them if it has none."""
        self._last_sync = time.monotonic()
        pairing = self._request('GET', '/api/pairing')
        self.pairing_code, self.pairing_step = pairing.get('code', ''), pairing.get('step', '')
        remote = self._request('GET', '/api/subscriptions').get('subscriptions', [])
        if remote:
            self.store.parent.mkdir(parents=True, exist_ok=True)
            self.store.write_text(json.dumps(remote), encoding='utf-8')
        elif self.store.is_file():
            saved = json.loads(self.store.read_text(encoding='utf-8'))
            if saved:
                remote = saved
                self._request('POST', '/api/restore', {'subscriptions': saved})
        self.status['subscribers'] = len(remote)

    def last_alert(self) -> dict | None:
        """What happened to the newest alert, for the demo page."""
        with self._lock:
            follow = self._follow
            return None if follow is None else {
                k: follow[k] for k in ('level', 'seen_after_s', 'acked_after_s', 'reminders')} | {
                'age_s': round(time.monotonic() - follow['t'], 1), 'reached': follow['reached']}

    def _start_following(self, item: dict, out: dict, took_s: float):
        if not out.get('id'):        # a service from before receipts existed: nothing to follow
            return
        with self._lock:
            old = self._follow
            again = item.get('reminder_of')
            if again is not None:
                if old is not None and old['key'] == again:
                    old['ids'].append((out['id'], time.monotonic() - old['t']))
                return
            self._follow = dict(key=out['id'], ids=[(out['id'], 0.)], item=item, t=time.monotonic(), sent_at=time.time(),
                                level=item['level'], reached=out.get('sent', 0), reminders=0, seen_after_s=None,
                                acked_after_s=None, upload_s=round(max(0., took_s - out.get('took_s', took_s)), 2), done=False)
            self._log(old)           # a newer alert replaces it

    def _check_answer(self):
        """Ask about the newest alert; remind when nobody answered a real DANGER."""
        with self._lock:
            follow = self._follow
            if follow is None or follow['done']:
                return
            ids, age = list(follow['ids']), time.monotonic() - follow['t']
        for event_id, offset in ids:         # offset: a reminder's own seconds start later than the first alert's
            try:
                state = self._request('GET', '/api/alert/' + event_id)
            except urllib.error.HTTPError as error:
                if error.code == 404:
                    continue                 # the service restarted and forgot it; a reminder gets a new id
                raise
            for key in ('seen_after_s', 'acked_after_s'):
                if follow[key] is None and state.get(key) is not None:
                    follow[key] = round(state[key] + offset, 2)
        if follow['acked_after_s'] is not None or age > self.FOLLOW_S:
            follow['done'] = True
            with self._lock:
                self._log(follow)
        elif (follow['item'].get('remind') and follow['reminders'] < self.REMINDERS
              and age >= (follow['reminders'] + 1) * self.REMIND_S):
            follow['reminders'] += 1
            self._put(dict(follow['item'], body='Nhắc lại, chưa ai trả lời: ' + follow['item']['body'],
                           reminder_of=follow['key']))

    def _log(self, follow: dict | None):
        if follow is None or follow.get('logged'):
            return
        follow['logged'] = True
        path = self.store.with_name('delivery.csv')
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            new = not path.is_file()
            with path.open('a', newline='', encoding='utf-8') as file:
                out = csv.DictWriter(file, LOG_FIELDS, extrasaction='ignore')
                if new:
                    out.writeheader()
                out.writerow(dict(follow, sent_at=time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(follow['sent_at']))))
        except OSError as error:         # open in Excel, for example: losing a row must not disturb the alerts
            print('delivery.csv:', type(error).__name__, flush=True)

    def frame(self):
        """A camera frame was processed: this machine is watching."""
        self._frame_t = time.monotonic()

    def camera_off(self):
        """The camera was turned off on purpose. Anything else that stops the frames counts as a failure."""
        self._frame_t = None

    def _heartbeat(self):
        now, last = time.monotonic(), self._frame_t
        watching = last is not None
        if watching and now - last >= self.HEARTBEAT_S:
            return            # the frames stopped by themselves: stay silent so the service raises the alarm
        if watching == self._told_watching and (not watching or now - self._beat_t < self.HEARTBEAT_S):
            return
        if now < self._retry_t:
            return
        self._retry_t = now + self.HEARTBEAT_S       # matters only when the request below fails
        self._request('POST', '/api/heartbeat', {'watching': watching})
        self._told_watching, self._beat_t, self._retry_t = watching, now, 0.

    def _keepalive(self):
        due = 0.
        while not self._stop.is_set():
            if time.monotonic() >= due:
                self.refresh(min_interval_s=0.)
                due = time.monotonic() + self.keepalive_s
            for step in (self._heartbeat, self._check_answer):
                try:
                    step()
                except Exception as error:
                    if getattr(error, 'code', None) != 404:      # 404: a service without heartbeats yet
                        self._link_down, self.status['last_error'] = True, _describe(error)
            self._stop.wait(self.POLL_S)

    def close(self):
        self._stop.set()
        if self._told_watching:          # say goodbye, or the phones hear "MẤT LIÊN LẠC" a minute later
            self.timeout_s = 3.
            try:
                self._request('POST', '/api/heartbeat', {'watching': False})
            except Exception:
                pass
