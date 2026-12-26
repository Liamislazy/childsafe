"""Non-blocking USB-Serial driver for the ChildSafe Arduino Local Caregiver Alert Hub.

Works alongside PhoneNotifier as a zero-internet backup channel plugged into the laptop
(away from the child):
  - Maps ChildSafe's (level, observation, phone_fault) into single-byte commands:
      'N' (normal & observable -> Green LED)
      'U' (unobservable / degraded -> Green OFF, Yellow blink)
      'C' (caution -> Yellow solid + short beep)
      'D' (danger -> Red solid + pulsed buzzer until cleared or ACK button pressed)
      'F' (phone network fault -> alternating Yellow/Red blink)
      'H' (periodic 3 s host heartbeat resetting the Arduino's 10 s watchdog)
  - Reads asynchronous physical button 'ACK' lines back from the Arduino and logs
    every hardware alert and caregiver reaction latency to `hardware_delivery.csv`.
  - Supports `port='sim'` (in-memory simulated hub) and `port='auto'` (USB-Serial auto-detect).
  - Never blocks or crashes the vision pipeline if pyserial is missing or the cable is unplugged.
"""
from __future__ import annotations

import csv
import datetime
from pathlib import Path
import threading
import time
from typing import Callable


CSV_FIELDS = ['sent_at', 'level', 'state', 'reason', 'acked_at', 'ack_after_s']


def map_state_char(level: int, observation: str = 'observable', *, phone_fault: bool = False) -> str:
    """Map ChildSafe risk level + observation state to hardware single-char protocol.

    Never lights Green ('N'/'G') when unobservable (no person / face turned away / mouth hidden).
    Uses 'G' when mouth is clearly tracked under limited/uncalibrated scope ('degraded') so
    the Green LED lights while the OLED still displays 'Quan sat han che'.
    """
    lvl = int(level or 0)
    if lvl >= 2:
        return 'D'
    if lvl == 1:
        return 'C'
    if phone_fault:
        return 'F'
    obs = str(observation or '').lower()
    if obs == 'observable':
        return 'N'
    if obs == 'degraded':
        return 'G'
    return 'U'


class _SimulatedSerial:
    """In-memory serial transport for `--arduino-port sim` and unit tests."""

    def __init__(self):
        self.sent: list[str] = []
        self._rx: list[bytes] = [b'READY:CHILDSAFE_HUB_V1\n']
        self._lock = threading.Lock()
        self.is_open = True

    def write(self, data: bytes) -> int:
        text = data.decode('ascii', errors='ignore')
        with self._lock:
            for ch in text:
                if ch not in ('\r', '\n', ' '):
                    self.sent.append(ch)
                    if ch == 'H':
                        self._rx.append(b'PONG\n')
                    elif ch == 'T':
                        self._rx.append(b'SELFTEST:OK\n')
        return len(data)

    def flush(self):
        pass

    def readline(self) -> bytes:
        with self._lock:
            return self._rx.pop(0) if self._rx else b''

    def trigger_ack(self):
        """Simulate the caregiver pressing the physical D2 ACK button."""
        with self._lock:
            self._rx.append(b'ACK\n')

    def close(self):
        self.is_open = False


def detect_arduino_port() -> str | None:
    """Best-effort auto-detection of an Arduino/CH340/CP210x USB-Serial port."""
    try:
        from serial.tools import list_ports
    except ImportError:
        return None
    hints = ('arduino', 'ch340', 'ch341', 'cp210', 'ftdi', 'usb serial', 'usb-serial', 'wch')
    ports = list(list_ports.comports())
    for p in ports:
        desc = f'{p.description or ""} {p.manufacturer or ""} {p.hwid or ""}'.lower()
        if any(h in desc for h in hints):
            return p.device
    return ports[0].device if len(ports) == 1 else None


class ArduinoHubNotifier:
    """Background USB-Serial client for the Arduino Local Caregiver Alert Hub."""

    def __init__(
        self,
        port: str = 'auto',
        *,
        baud: int = 115200,
        log_path: str | Path | None = None,
        heartbeat_s: float = 3.0,
        on_ack: Callable[[dict], None] | None = None,
        transport=None,
        manage_log: bool = True,
    ):
        self.requested_port = str(port)
        self.baud = int(baud)
        self.log_path = Path(log_path) if log_path is not None else Path('outputs/phone_alerts/hardware_delivery.csv')
        self.heartbeat_s = float(heartbeat_s)
        self.on_ack = on_ack
        self._manage_log = bool(manage_log)

        self.port_name: str = ''
        self.error: str = ''
        self.connected: bool = False
        self.ready: bool = False
        self.last_state: str = ''
        self.ack_count: int = 0
        self.watchdog_timeouts: int = 0

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._serial = None
        self._pending_alert: dict | None = None
        self._history: list[dict] = []
        self._last_tx_t: float = 0.0
        self._thread: threading.Thread | None = None

        self._open(transport)

    def _open(self, transport):
        if transport is not None:
            self._serial = transport
            self.port_name = 'custom'
            self.connected = True
        elif self.requested_port.lower() == 'sim':
            self._serial = _SimulatedSerial()
            self.port_name = 'sim'
            self.connected = True
        else:
            try:
                import serial
            except ImportError:
                self.error = 'pyserial is not installed (pip install pyserial)'
                return
            port = detect_arduino_port() if self.requested_port.lower() == 'auto' else self.requested_port
            if not port:
                self.error = 'no Arduino USB-Serial port found'
                return
            try:
                self._serial = serial.Serial(port, self.baud, timeout=0.1, write_timeout=0.5)
                self.port_name = port
                self.connected = True
            except Exception as exc:
                self.error = f'{type(exc).__name__}: {exc}'
                return

        self._last_tx_t = time.monotonic()
        self._thread = threading.Thread(target=self._loop, name='arduino-hub', daemon=True)
        self._thread.start()

    @property
    def ok(self) -> bool:
        return self.connected and not self.error

    def _send_char(self, ch: str) -> bool:
        if not self.connected or self._serial is None:
            return False
        try:
            self._serial.write((ch + '\n').encode('ascii'))
            self._serial.flush()
            self._last_tx_t = time.monotonic()
            return True
        except Exception as exc:
            self.error = f'{type(exc).__name__}: {exc}'
            self.connected = False
            return False

    def update(self, level: int, observation: str = 'observable', reason: str = '', *, phone_fault: bool = False) -> str:
        """Push the current ChildSafe state to the Arduino (deduplicated to avoid serial spam)."""
        ch = map_state_char(level, observation, phone_fault=phone_fault)
        now_mono = time.monotonic()
        with self._lock:
            changed = ch != self.last_state
            if changed:
                if self._send_char(ch):
                    self.last_state = ch
                    if self._manage_log and ch in ('C', 'D'):
                        self._pending_alert = dict(
                            sent_mono=now_mono,
                            sent_at=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                            level=int(level),
                            state=ch,
                            reason=str(reason or ''),
                            acked_at='',
                            ack_after_s='',
                        )
                        self._history.append(self._pending_alert)
            elif now_mono - self._last_tx_t >= self.heartbeat_s:
                self._send_char('H')
        return ch

    def self_test(self) -> bool:
        with self._lock:
            return self._send_char('T')

    def _handle_line(self, line: str):
        text = line.strip()
        if not text:
            return
        if text.startswith('READY:'):
            self.ready = True
            with self._lock:
                if self.last_state:
                    self._send_char(self.last_state)
            return
        if text == 'WATCHDOG_TIMEOUT':
            self.watchdog_timeouts += 1
            return
        if text == 'ACK':
            cb_record = None
            with self._lock:
                if self._manage_log and self._pending_alert is not None and not self._pending_alert['acked_at']:
                    dt = max(0.0, time.monotonic() - self._pending_alert['sent_mono'])
                    self._pending_alert['acked_at'] = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    self._pending_alert['ack_after_s'] = round(dt, 2)
                    cb_record = {k: self._pending_alert[k] for k in CSV_FIELDS}
                    self._append_csv(cb_record)
                elif not self._manage_log:
                    cb_record = dict(event='ack', transport='serial', state=self.last_state)
            if cb_record is not None and self.on_ack is not None:
                try:
                    self.on_ack(cb_record)
                except Exception:
                    pass
            with self._lock:
                self.ack_count += 1

    def _append_csv(self, row: dict):
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            exists = self.log_path.is_file() and self.log_path.stat().st_size > 0
            with open(self.log_path, 'a', newline='', encoding='utf-8') as fh:
                writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
                if not exists:
                    writer.writeheader()
                writer.writerow({k: row.get(k, '') for k in CSV_FIELDS})
        except OSError:
            pass

    def _loop(self):
        while not self._stop.is_set():
            ser = self._serial
            if not self.connected or ser is None:
                break
            try:
                raw = ser.readline()
                if raw:
                    self._handle_line(raw.decode('ascii', errors='ignore'))
                else:
                    time.sleep(0.02)
            except Exception as exc:
                self.error = f'{type(exc).__name__}: {exc}'
                self.connected = False
                break
            if time.monotonic() - self._last_tx_t >= self.heartbeat_s:
                with self._lock:
                    self._send_char('H')

    def flush_unacked(self):
        """Write any sent-but-unacked hardware alerts to CSV on shutdown."""
        if not self._manage_log:
            return
        with self._lock:
            for item in self._history:
                if not item.get('_flushed') and not item['acked_at']:
                    self._append_csv(item)
                    item['_flushed'] = True

    def status(self) -> dict:
        return dict(
            connected=self.connected,
            ready=self.ready,
            port=self.port_name,
            last_state=self.last_state,
            ack_count=self.ack_count,
            watchdog_timeouts=self.watchdog_timeouts,
            error=self.error,
        )

    def close(self):
        self._stop.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self.flush_unacked()
        with self._lock:
            if self._serial is not None:
                try:
                    self._send_char('U')
                except Exception:
                    pass
                try:
                    self._serial.close()
                except Exception:
                    pass
                self._serial = None
                self.connected = False
