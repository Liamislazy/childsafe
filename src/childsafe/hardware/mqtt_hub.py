"""Zero-dependency local LAN MQTT 3.1.1 bridge, embedded broker, and Dual-Mode failover hub.

Supports the ChildSafe ESP32 Caregiver Alert Hub (`hardware/esp32_caregiver_hub/esp32_caregiver_hub.ino`)
without requiring `paho-mqtt` or an external Mosquitto install:
  - `EmbeddedMqttBroker`: lightweight local LAN MQTT 3.1.1 broker (`--mqtt-broker auto`, port 1883)
    supporting optional username/password auth, QoS 0/1, retained messages, wildcard subscriptions,
    and Last Will & Testament (LWT) offline detection.
  - `LocalMqttClient`: thread-safe stdlib TCP MQTT 3.1.1 client compatible with both `EmbeddedMqttBroker`
    and external brokers such as Eclipse Mosquitto.
  - `MqttCaregiverHub`: non-blocking caregiver alert hub publishing ChildSafe states (`N/U/C/D/F/H/T`)
    as JSON to `<prefix>/cmd`, receiving physical button ACKs on `<prefix>/ack`, and tracking ESP32
    online/offline LWT on `<prefix>/status`.
  - `DualModeCaregiverHub`: unified MQTT primary + USB-Serial (`ArduinoHubNotifier`) automatic failover
    hub with deduplicated `hardware_delivery.csv` logging.

Privacy & safety:
  - Local LAN only (no cloud relay, no images/video ever transmitted).
  - Never emits 'N' (Green LED) unless ChildSafe confirms `observation == 'observable'`.
  - Never blocks or crashes the vision pipeline if Wi-Fi, MQTT, or USB drops.
"""
from __future__ import annotations

import csv
import datetime
import json
from pathlib import Path
import socket
import struct
import threading
import time
from typing import Callable

from childsafe.hardware.arduino_hub import ArduinoHubNotifier, map_state_char

CSV_FIELDS_HW = ['sent_at', 'level', 'state', 'reason', 'acked_at', 'ack_after_s', 'transport']

# MQTT 3.1.1 packet types
_PKT_CONNECT = 1
_PKT_CONNACK = 2
_PKT_PUBLISH = 3
_PKT_PUBACK = 4
_PKT_SUBSCRIBE = 8
_PKT_SUBACK = 9
_PKT_UNSUBSCRIBE = 10
_PKT_UNSUBACK = 11
_PKT_PINGREQ = 12
_PKT_PINGRESP = 13
_PKT_DISCONNECT = 14


def _encode_remaining_length(length: int) -> bytes:
    if length < 0:
        raise ValueError('negative remaining length')
    out = bytearray()
    while True:
        byte = length % 128
        length //= 128
        if length > 0:
            byte |= 0x80
        out.append(byte)
        if length == 0:
            break
    return bytes(out)


def _encode_utf8(text: str) -> bytes:
    raw = str(text).encode('utf-8')
    return struct.pack('!H', len(raw)) + raw


def _read_exact(sock: socket.socket, n: int) -> bytes | None:
    if n == 0:
        return b''
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def _read_packet(sock: socket.socket) -> tuple[int, int, bytes] | None:
    first = _read_exact(sock, 1)
    if not first:
        return None
    header = first[0]
    pkt_type = (header >> 4) & 0x0F
    flags = header & 0x0F

    mult = 1
    rem_len = 0
    for _ in range(4):
        b = _read_exact(sock, 1)
        if not b:
            return None
        val = b[0]
        rem_len += (val & 0x7F) * mult
        if (val & 0x80) == 0:
            break
        mult *= 128
    else:
        raise ValueError('malformed MQTT remaining length')

    payload = _read_exact(sock, rem_len)
    if payload is None:
        return None
    return pkt_type, flags, payload


def _decode_utf8(buf: bytes, offset: int) -> tuple[str, int]:
    if offset + 2 > len(buf):
        raise ValueError('truncated MQTT string length')
    slen = struct.unpack('!H', buf[offset:offset + 2])[0]
    offset += 2
    if offset + slen > len(buf):
        raise ValueError('truncated MQTT string data')
    return buf[offset:offset + slen].decode('utf-8', errors='replace'), offset + slen


def _decode_bytes(buf: bytes, offset: int) -> tuple[bytes, int]:
    if offset + 2 > len(buf):
        raise ValueError('truncated MQTT bytes length')
    slen = struct.unpack('!H', buf[offset:offset + 2])[0]
    offset += 2
    if offset + slen > len(buf):
        raise ValueError('truncated MQTT bytes data')
    return buf[offset:offset + slen], offset + slen


def build_connect(
    client_id: str,
    *,
    keepalive: int = 15,
    username: str = '',
    password: str = '',
    will_topic: str = '',
    will_payload: bytes = b'',
    will_qos: int = 1,
    will_retain: bool = True,
    clean_session: bool = True,
) -> bytes:
    flags = 0x02 if clean_session else 0x00
    body = bytearray()
    body.extend(_encode_utf8(client_id))
    if will_topic:
        flags |= 0x04 | ((will_qos & 0x03) << 3)
        if will_retain:
            flags |= 0x20
        body.extend(_encode_utf8(will_topic))
        body.extend(struct.pack('!H', len(will_payload)) + will_payload)
    if username:
        flags |= 0x80
        body.extend(_encode_utf8(username))
    if password:
        flags |= 0x40
        pw = password.encode('utf-8')
        body.extend(struct.pack('!H', len(pw)) + pw)
    var_hdr = _encode_utf8('MQTT') + bytes([4, flags]) + struct.pack('!H', int(keepalive))
    rem = var_hdr + bytes(body)
    return bytes([_PKT_CONNECT << 4]) + _encode_remaining_length(len(rem)) + rem


def parse_connect(payload: bytes) -> dict:
    proto, off = _decode_utf8(payload, 0)
    if off + 4 > len(payload):
        raise ValueError('truncated CONNECT header')
    level = payload[off]
    flags = payload[off + 1]
    keepalive = struct.unpack('!H', payload[off + 2:off + 4])[0]
    off += 4
    client_id, off = _decode_utf8(payload, off)
    will_topic = ''
    will_payload = b''
    will_qos = (flags >> 3) & 0x03
    will_retain = bool(flags & 0x20)
    if flags & 0x04:
        will_topic, off = _decode_utf8(payload, off)
        will_payload, off = _decode_bytes(payload, off)
    username = ''
    password = ''
    if flags & 0x80:
        username, off = _decode_utf8(payload, off)
    if flags & 0x40:
        pw_bytes, off = _decode_bytes(payload, off)
        password = pw_bytes.decode('utf-8', errors='replace')
    return dict(
        proto=proto,
        level=level,
        flags=flags,
        keepalive=keepalive,
        client_id=client_id,
        will_topic=will_topic,
        will_payload=will_payload,
        will_qos=will_qos,
        will_retain=will_retain,
        username=username,
        password=password,
    )


def build_connack(return_code: int = 0) -> bytes:
    return bytes([_PKT_CONNACK << 4, 2, 0, return_code & 0xFF])


def build_publish(topic: str, payload: bytes, *, qos: int = 0, retain: bool = False, packet_id: int | None = None) -> bytes:
    flags = ((qos & 0x03) << 1) | (0x01 if retain else 0x00)
    rem = bytearray(_encode_utf8(topic))
    if qos > 0:
        if packet_id is None:
            raise ValueError('QoS > 0 requires packet_id')
        rem.extend(struct.pack('!H', packet_id & 0xFFFF))
    rem.extend(payload)
    return bytes([(_PKT_PUBLISH << 4) | flags]) + _encode_remaining_length(len(rem)) + bytes(rem)


def parse_publish(flags: int, payload: bytes) -> tuple[str, bytes, int, bool, int | None]:
    qos = (flags >> 1) & 0x03
    retain = bool(flags & 0x01)
    topic, off = _decode_utf8(payload, 0)
    pid = None
    if qos > 0:
        if off + 2 > len(payload):
            raise ValueError('truncated PUBLISH packet id')
        pid = struct.unpack('!H', payload[off:off + 2])[0]
        off += 2
    return topic, payload[off:], qos, retain, pid


def build_puback(packet_id: int) -> bytes:
    return bytes([_PKT_PUBACK << 4, 2]) + struct.pack('!H', packet_id & 0xFFFF)


def build_subscribe(packet_id: int, topics: list[tuple[str, int]]) -> bytes:
    rem = bytearray(struct.pack('!H', packet_id & 0xFFFF))
    for topic, qos in topics:
        rem.extend(_encode_utf8(topic))
        rem.append(qos & 0x03)
    return bytes([(_PKT_SUBSCRIBE << 4) | 0x02]) + _encode_remaining_length(len(rem)) + bytes(rem)


def parse_subscribe(payload: bytes) -> tuple[int, list[tuple[str, int]]]:
    if len(payload) < 2:
        raise ValueError('truncated SUBSCRIBE')
    pid = struct.unpack('!H', payload[:2])[0]
    off = 2
    topics = []
    while off < len(payload):
        t, off = _decode_utf8(payload, off)
        if off >= len(payload):
            raise ValueError('missing QoS byte in SUBSCRIBE')
        topics.append((t, payload[off] & 0x03))
        off += 1
    return pid, topics


def build_suback(packet_id: int, granted_qos: list[int]) -> bytes:
    rem = struct.pack('!H', packet_id & 0xFFFF) + bytes(q & 0xFF for q in granted_qos)
    return bytes([_PKT_SUBACK << 4]) + _encode_remaining_length(len(rem)) + rem


def build_pingreq() -> bytes:
    return bytes([_PKT_PINGREQ << 4, 0])


def build_pingresp() -> bytes:
    return bytes([_PKT_PINGRESP << 4, 0])


def build_disconnect() -> bytes:
    return bytes([_PKT_DISCONNECT << 4, 0])


def topic_matches(pattern: str, topic: str) -> bool:
    """MQTT 3.1.1 topic filter matcher supporting '+' and '#'."""
    if pattern == '#' or pattern == topic:
        return True
    p_parts = pattern.split('/')
    t_parts = topic.split('/')
    for i, part in enumerate(p_parts):
        if part == '#':
            return True
        if i >= len(t_parts):
            return False
        if part != '+' and part != t_parts[i]:
            return False
    return len(p_parts) == len(t_parts)


class _BrokerClient:
    def __init__(self, sock: socket.socket, client_id: str, will: tuple[str, bytes, int, bool] | None):
        self.sock = sock
        self.client_id = client_id
        self.will = will
        self.clean_disconnect = False
        self.subscriptions: dict[str, int] = {}
        self.send_lock = threading.Lock()
        self.next_pid = 1

    def send(self, data: bytes) -> bool:
        with self.send_lock:
            try:
                self.sock.sendall(data)
                return True
            except OSError:
                return False


class EmbeddedMqttBroker:
    """Lightweight stdlib MQTT 3.1.1 broker for local LAN ESP32 deployment (`--mqtt-broker auto`)."""

    def __init__(self, host: str = '0.0.0.0', port: int = 1883, *, username: str = '', password: str = ''):
        self.host = host
        self.requested_port = int(port)
        self.port = int(port)
        self.username = str(username or '')
        self.password = str(password or '')

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._server: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._clients: dict[str, _BrokerClient] = {}
        self._retained: dict[str, tuple[bytes, int]] = {}
        self.running = False
        self.error = ''

    def start(self) -> bool:
        try:
            srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((self.host, self.requested_port))
            srv.listen(16)
            srv.settimeout(0.3)
            self._server = srv
            self.port = int(srv.getsockname()[1])
            self.running = True
            self._accept_thread = threading.Thread(target=self._accept_loop, name='mqtt-broker-accept', daemon=True)
            self._accept_thread.start()
            return True
        except OSError as exc:
            self.error = f'{type(exc).__name__}: {exc}'
            self.running = False
            return False

    def _accept_loop(self):
        srv = self._server
        while not self._stop.is_set() and srv is not None:
            try:
                conn, _addr = srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_client, args=(conn,), name='mqtt-broker-client', daemon=True).start()

    def _broadcast(self, topic: str, payload: bytes, qos: int, retain: bool):
        with self._lock:
            if retain:
                if payload:
                    self._retained[topic] = (payload, qos)
                else:
                    self._retained.pop(topic, None)
            targets = [
                (client, min(qos, sub_qos))
                for client in list(self._clients.values())
                for pat, sub_qos in list(client.subscriptions.items())
                if topic_matches(pat, topic)
            ]
        # Deduplicate per client (highest matched QoS)
        per_client: dict[int, tuple[_BrokerClient, int]] = {}
        for client, eff_qos in targets:
            key = id(client)
            if key not in per_client or eff_qos > per_client[key][1]:
                per_client[key] = (client, eff_qos)
        for client, eff_qos in per_client.values():
            pid = None
            if eff_qos > 0:
                client.next_pid = (client.next_pid % 65535) + 1
                pid = client.next_pid
            pkt = build_publish(topic, payload, qos=eff_qos, retain=False, packet_id=pid)
            client.send(pkt)

    def _handle_client(self, conn: socket.socket):
        client: _BrokerClient | None = None
        try:
            conn.settimeout(5.0)
            pkt = _read_packet(conn)
            if pkt is None or pkt[0] != _PKT_CONNECT:
                return
            info = parse_connect(pkt[2])
            if self.username and (info['username'] != self.username or info['password'] != self.password):
                conn.sendall(build_connack(4))
                return
            cid = info['client_id'] or f'anon-{id(conn)}'
            will = (info['will_topic'], info['will_payload'], info['will_qos'], info['will_retain']) if info['will_topic'] else None
            client = _BrokerClient(conn, cid, will)
            old_client = None
            with self._lock:
                old_client = self._clients.get(cid)
                if old_client is not None:
                    old_client.clean_disconnect = True  # takeover does not trigger stale LWT
                self._clients[cid] = client
            if old_client is not None:
                try:
                    old_client.sock.close()
                except OSError:
                    pass
            conn.sendall(build_connack(0))

            keepalive = max(5, int(info['keepalive'] or 15))
            conn.settimeout(max(1.0, keepalive * 1.6))

            while not self._stop.is_set():
                try:
                    pkt = _read_packet(conn)
                except socket.timeout:
                    # Keepalive expired without PINGREQ -> abrupt disconnect (triggers LWT)
                    break
                if pkt is None:
                    break
                ptype, flags, payload = pkt
                if ptype == _PKT_PUBLISH:
                    topic, data, qos, retain, pid = parse_publish(flags, payload)
                    if qos == 1 and pid is not None:
                        client.send(build_puback(pid))
                    self._broadcast(topic, data, qos, retain)
                elif ptype == _PKT_SUBSCRIBE:
                    pid, topics = parse_subscribe(payload)
                    granted = []
                    retained_to_send = []
                    with self._lock:
                        for pat, req_qos in topics:
                            eff = min(req_qos, 1)
                            client.subscriptions[pat] = eff
                            granted.append(eff)
                            for r_topic, (r_payload, r_qos) in self._retained.items():
                                if topic_matches(pat, r_topic):
                                    retained_to_send.append((r_topic, r_payload, min(eff, r_qos)))
                    client.send(build_suback(pid, granted))
                    for r_topic, r_payload, r_qos in retained_to_send:
                        r_pid = None
                        if r_qos > 0:
                            client.next_pid = (client.next_pid % 65535) + 1
                            r_pid = client.next_pid
                        client.send(build_publish(r_topic, r_payload, qos=r_qos, retain=True, packet_id=r_pid))
                elif ptype == _PKT_UNSUBSCRIBE:
                    pid = struct.unpack('!H', payload[:2])[0]
                    off = 2
                    with self._lock:
                        while off < len(payload):
                            pat, off = _decode_utf8(payload, off)
                            client.subscriptions.pop(pat, None)
                    client.send(bytes([_PKT_UNSUBACK << 4, 2]) + struct.pack('!H', pid))
                elif ptype == _PKT_PINGREQ:
                    client.send(build_pingresp())
                elif ptype == _PKT_DISCONNECT:
                    client.clean_disconnect = True
                    break
                elif ptype == _PKT_PUBACK:
                    pass
        except (OSError, ValueError):
            pass
        finally:
            try:
                conn.close()
            except OSError:
                pass
            if client is not None:
                fire_will = False
                with self._lock:
                    if self._clients.get(client.client_id) is client:
                        del self._clients[client.client_id]
                        fire_will = (not client.clean_disconnect) and (client.will is not None)
                if fire_will and not self._stop.is_set() and client.will is not None:
                    w_topic, w_payload, w_qos, w_retain = client.will
                    self._broadcast(w_topic, w_payload, w_qos, w_retain)

    def stop(self):
        self._stop.set()
        self.running = False
        if self._server is not None:
            try:
                self._server.close()
            except OSError:
                pass
            self._server = None
        with self._lock:
            clients = list(self._clients.values())
            self._clients.clear()
        for c in clients:
            c.clean_disconnect = True
            try:
                c.sock.close()
            except OSError:
                pass
        if self._accept_thread is not None and self._accept_thread.is_alive():
            self._accept_thread.join(timeout=1.0)


class LocalMqttClient:
    """Thread-safe zero-dependency MQTT 3.1.1 client with automatic background reconnect."""

    def __init__(
        self,
        host: str,
        port: int = 1883,
        *,
        client_id: str = 'childsafe-host',
        username: str = '',
        password: str = '',
        keepalive: int = 15,
        subscriptions: list[tuple[str, int]] | None = None,
        on_message: Callable[[str, bytes], None] | None = None,
        reconnect_s: float = 2.0,
    ):
        self.host = host
        self.port = int(port)
        self.client_id = client_id
        self.username = str(username or '')
        self.password = str(password or '')
        self.keepalive = int(keepalive)
        self.subscriptions = list(subscriptions or [])
        self.on_message = on_message
        self.reconnect_s = float(reconnect_s)

        self.connected = False
        self.error = ''
        self._stop = threading.Event()
        self._sock: socket.socket | None = None
        self._send_lock = threading.Lock()
        self._pid = 1
        self._last_tx = 0.0
        self._thread: threading.Thread | None = None

    def start(self) -> bool:
        ok = self._connect_once()
        self._thread = threading.Thread(target=self._loop, name='mqtt-client', daemon=True)
        self._thread.start()
        return ok

    def _next_pid(self) -> int:
        self._pid = (self._pid % 65535) + 1
        return self._pid

    def _connect_once(self) -> bool:
        sock = None
        try:
            sock = socket.create_connection((self.host, self.port), timeout=2.0)
            sock.settimeout(2.0)
            sock.sendall(build_connect(
                self.client_id,
                keepalive=self.keepalive,
                username=self.username,
                password=self.password,
            ))
            resp = _read_packet(sock)
            if resp is None or resp[0] != _PKT_CONNACK or len(resp[2]) < 2 or resp[2][1] != 0:
                code = resp[2][1] if (resp and len(resp[2]) >= 2) else -1
                raise OSError(f'MQTT CONNACK rejected (code={code})')
            sock.settimeout(0.25)
            with self._send_lock:
                self._sock = sock
                self.connected = True
                self.error = ''
                self._last_tx = time.monotonic()
            if self.subscriptions:
                self._send_raw(build_subscribe(self._next_pid(), self.subscriptions))
            return True
        except OSError as exc:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass
            self.connected = False
            self.error = f'{type(exc).__name__}: {exc}'
            return False

    def _send_raw(self, data: bytes) -> bool:
        with self._send_lock:
            if not self.connected or self._sock is None:
                return False
            try:
                self._sock.sendall(data)
                self._last_tx = time.monotonic()
                return True
            except OSError as exc:
                self.error = f'{type(exc).__name__}: {exc}'
                self.connected = False
                return False

    def publish(self, topic: str, payload: bytes | str, *, qos: int = 0, retain: bool = False) -> bool:
        raw = payload.encode('utf-8') if isinstance(payload, str) else bytes(payload)
        pid = self._next_pid() if qos > 0 else None
        return self._send_raw(build_publish(topic, raw, qos=qos, retain=retain, packet_id=pid))

    def _close_sock(self, send_disconnect: bool = False):
        with self._send_lock:
            sock = self._sock
            self._sock = None
            self.connected = False
        if sock is not None:
            if send_disconnect:
                try:
                    sock.sendall(build_disconnect())
                except OSError:
                    pass
            try:
                sock.close()
            except OSError:
                pass

    def _loop(self):
        while not self._stop.is_set():
            if not self.connected or self._sock is None:
                if self._stop.wait(self.reconnect_s):
                    break
                self._connect_once()
                continue
            try:
                pkt = _read_packet(self._sock)
                if pkt is None:
                    self._close_sock(False)
                    continue
                ptype, flags, payload = pkt
                if ptype == _PKT_PUBLISH:
                    topic, data, qos, _retain, pid = parse_publish(flags, payload)
                    if qos == 1 and pid is not None:
                        self._send_raw(build_puback(pid))
                    if self.on_message is not None:
                        try:
                            self.on_message(topic, data)
                        except Exception:
                            pass
            except socket.timeout:
                if time.monotonic() - self._last_tx >= max(2.0, self.keepalive * 0.5):
                    self._send_raw(build_pingreq())
            except (OSError, ValueError) as exc:
                self.error = f'{type(exc).__name__}: {exc}'
                self._close_sock(False)

    def close(self):
        self._stop.set()
        self._close_sock(send_disconnect=True)
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)


def _append_hw_csv(path: Path, row: dict):
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        exists = path.is_file() and path.stat().st_size > 0
        with open(path, 'a', newline='', encoding='utf-8') as fh:
            writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS_HW)
            if not exists:
                writer.writeheader()
            writer.writerow({k: row.get(k, '') for k in CSV_FIELDS_HW})
    except OSError:
        pass


def _parse_broker_spec(broker: str, default_port: int) -> tuple[str, int, bool]:
    text = str(broker or '').strip()
    if text.lower() in ('auto', 'embedded', 'local'):
        return '127.0.0.1', int(default_port), True
    if ':' in text and not text.startswith('['):
        host, port_s = text.rsplit(':', 1)
        return host, int(port_s), False
    return text, int(default_port), False


class MqttCaregiverHub:
    """Non-blocking Local LAN MQTT bridge for the ChildSafe ESP32 Caregiver Alert Hub."""

    def __init__(
        self,
        broker: str = 'auto',
        *,
        port: int = 1883,
        topic_prefix: str = 'childsafe/hub',
        username: str = '',
        password: str = '',
        bind_host: str = '0.0.0.0',
        log_path: str | Path | None = None,
        heartbeat_s: float = 3.0,
        on_ack: Callable[[dict], None] | None = None,
        manage_log: bool = True,
    ):
        self.requested_broker = str(broker)
        self.topic_prefix = str(topic_prefix or 'childsafe/hub').strip('/')
        self.topic_cmd = f'{self.topic_prefix}/cmd'
        self.topic_ack = f'{self.topic_prefix}/ack'
        self.topic_status = f'{self.topic_prefix}/status'
        self.topic_telemetry = f'{self.topic_prefix}/telemetry'

        self.log_path = Path(log_path) if log_path is not None else Path('outputs/phone_alerts/hardware_delivery.csv')
        self.heartbeat_s = float(heartbeat_s)
        self.on_ack = on_ack
        self._manage_log = bool(manage_log)

        self.last_state: str = ''
        self.ack_count: int = 0
        self.watchdog_timeouts: int = 0
        self.device_online: bool = False
        self.device_ip: str = ''
        self.device_id: str = ''
        self.last_rssi: int | None = None
        self.error: str = ''

        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._seq: int = 0
        self._pending_alert: dict | None = None
        self._history: list[dict] = []
        self._last_tx_t: float = 0.0
        self._broker: EmbeddedMqttBroker | None = None
        self._client: LocalMqttClient | None = None
        self._hb_thread: threading.Thread | None = None

        host, resolved_port, use_embedded = _parse_broker_spec(broker, port)
        self.embedded = use_embedded
        if use_embedded:
            self._broker = EmbeddedMqttBroker(bind_host, resolved_port, username=username, password=password)
            if not self._broker.start():
                self.error = f'embedded MQTT broker failed: {self._broker.error}'
                return
            resolved_port = self._broker.port
        self.host = host
        self.port = resolved_port

        self._client = LocalMqttClient(
            self.host,
            self.port,
            client_id=f'childsafe-host-{int(time.time() * 1000) % 100000}',
            username=username,
            password=password,
            subscriptions=[
                (self.topic_ack, 1),
                (self.topic_status, 1),
                (self.topic_telemetry, 0),
            ],
            on_message=self._on_message,
        )
        self._client.start()
        self._last_tx_t = time.monotonic()
        self._hb_thread = threading.Thread(target=self._heartbeat_loop, name='mqtt-hub-hb', daemon=True)
        self._hb_thread.start()

    @property
    def connected(self) -> bool:
        return bool(self._client is not None and self._client.connected)

    @property
    def ok(self) -> bool:
        if self._broker is not None and not self._broker.running:
            return False
        return self.connected and not self.error

    @property
    def broker_address(self) -> str:
        mode = 'embedded' if self.embedded else 'external'
        return f'{mode}:{self.host}:{self.port}'

    def _publish_cmd(self, ch: str, *, level: int = 0, observation: str = '', reason: str = '') -> bool:
        if self._client is None or not self._client.connected:
            return False
        self._seq += 1
        payload = json.dumps(
            dict(
                state=ch,
                level=int(level),
                observation=str(observation),
                reason=str(reason or '')[:60],
                seq=self._seq,
            ),
            ensure_ascii=True,
            separators=(',', ':'),
        )
        ok = self._client.publish(self.topic_cmd, payload, qos=1, retain=False)
        if ok:
            self._last_tx_t = time.monotonic()
        return ok

    def update(self, level: int, observation: str = 'observable', reason: str = '', *, phone_fault: bool = False) -> str:
        ch = map_state_char(level, observation, phone_fault=phone_fault)
        now_mono = time.monotonic()
        with self._lock:
            changed = ch != self.last_state
            if changed:
                if self._publish_cmd(ch, level=level, observation=observation, reason=reason):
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
                            transport='mqtt',
                        )
                        self._history.append(self._pending_alert)
            elif now_mono - self._last_tx_t >= self.heartbeat_s:
                self._publish_cmd('H')
        return ch

    def self_test(self) -> bool:
        with self._lock:
            return self._publish_cmd('T')

    def _on_message(self, topic: str, data: bytes):
        text = data.decode('utf-8', errors='replace').strip()
        parsed = None
        if text.startswith('{'):
            try:
                parsed = json.loads(text)
            except ValueError:
                parsed = None

        if topic == self.topic_status:
            if isinstance(parsed, dict):
                status = str(parsed.get('status', '')).lower()
                self.device_online = status == 'online'
                if parsed.get('ip'):
                    self.device_ip = str(parsed['ip'])
                if parsed.get('device'):
                    self.device_id = str(parsed['device'])
            else:
                self.device_online = text.lower() == 'online'
            return

        if topic == self.topic_telemetry:
            if isinstance(parsed, dict):
                ev = str(parsed.get('event', '')).lower()
                if ev == 'watchdog_timeout':
                    self.watchdog_timeouts += 1
                if 'rssi' in parsed:
                    try:
                        self.last_rssi = int(parsed['rssi'])
                    except (TypeError, ValueError):
                        pass
            elif text == 'WATCHDOG_TIMEOUT':
                self.watchdog_timeouts += 1
            return

        if topic == self.topic_ack:
            cb_record = None
            with self._lock:
                if self._manage_log and self._pending_alert is not None and not self._pending_alert['acked_at']:
                    dt = max(0.0, time.monotonic() - self._pending_alert['sent_mono'])
                    self._pending_alert['acked_at'] = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    self._pending_alert['ack_after_s'] = round(dt, 2)
                    self._pending_alert['transport'] = 'mqtt'
                    cb_record = {k: self._pending_alert[k] for k in CSV_FIELDS_HW}
                    _append_hw_csv(self.log_path, cb_record)
                elif not self._manage_log:
                    cb_record = dict(
                        event='ack',
                        transport='mqtt',
                        state=(parsed or {}).get('state', self.last_state) if isinstance(parsed, dict) else self.last_state,
                    )
            if cb_record is not None and self.on_ack is not None:
                try:
                    self.on_ack(cb_record)
                except Exception:
                    pass
            with self._lock:
                self.ack_count += 1

    def _heartbeat_loop(self):
        while not self._stop.wait(min(0.5, max(0.05, self.heartbeat_s * 0.5))):
            if self.connected and (time.monotonic() - self._last_tx_t >= self.heartbeat_s):
                with self._lock:
                    self._publish_cmd('H')

    def flush_unacked(self):
        if not self._manage_log:
            return
        with self._lock:
            for item in self._history:
                if not item.get('_flushed') and not item['acked_at']:
                    _append_hw_csv(self.log_path, item)
                    item['_flushed'] = True

    def status(self) -> dict:
        return dict(
            mode='mqtt',
            broker=self.broker_address,
            embedded_broker=self.embedded,
            topic_prefix=self.topic_prefix,
            connected=self.connected,
            device_online=self.device_online,
            device_id=self.device_id,
            device_ip=self.device_ip,
            last_rssi=self.last_rssi,
            last_state=self.last_state,
            ack_count=self.ack_count,
            watchdog_timeouts=self.watchdog_timeouts,
            error=self.error or (self._client.error if self._client and not self._client.connected else ''),
        )

    def close(self):
        self._stop.set()
        if self._hb_thread is not None and self._hb_thread.is_alive():
            self._hb_thread.join(timeout=1.0)
        self.flush_unacked()
        with self._lock:
            if self._client is not None and self._client.connected:
                try:
                    self._publish_cmd('U', level=0, observation='unobservable')
                    time.sleep(0.03)
                except Exception:
                    pass
        if self._client is not None:
            self._client.close()
            self._client = None
        if self._broker is not None:
            self._broker.stop()
            self._broker = None


class DualModeCaregiverHub:
    """Unified ESP32 Caregiver Hub: Local LAN MQTT primary + automatic USB-Serial failover.

    Routing rule:
      - When MQTT is connected AND the ESP32 device is online (`device_online == True`), commands
        go over Local LAN MQTT (`active_transport == 'mqtt'`).
      - Whenever MQTT is disconnected OR the ESP32 LWT reports offline (or hasn't connected to Wi-Fi
        yet), commands automatically fail over to USB-Serial (`active_transport == 'serial'`).
      - Physical button ACKs arriving on either transport (or both simultaneously) are deduplicated
        into a single latency record in `hardware_delivery.csv`.
    """

    def __init__(
        self,
        mqtt_hub: MqttCaregiverHub | None = None,
        serial_hub: ArduinoHubNotifier | None = None,
        *,
        log_path: str | Path | None = None,
        on_ack: Callable[[dict], None] | None = None,
    ):
        self.mqtt_hub = mqtt_hub
        self.serial_hub = serial_hub
        self.log_path = Path(log_path) if log_path is not None else Path('outputs/phone_alerts/hardware_delivery.csv')
        self.on_ack = on_ack

        self._lock = threading.Lock()
        self._pending_alert: dict | None = None
        self._history: list[dict] = []
        self.last_state: str = ''
        self.active_transport: str = 'none'
        self.failover_count: int = 0
        self.ack_count: int = 0

        if self.mqtt_hub is not None:
            self.mqtt_hub._manage_log = False
            self.mqtt_hub.on_ack = lambda _rec: self._handle_ack('mqtt')
        if self.serial_hub is not None:
            self.serial_hub._manage_log = False
            self.serial_hub.on_ack = lambda _rec: self._handle_ack('serial')

    @property
    def ok(self) -> bool:
        return bool((self.mqtt_hub and self.mqtt_hub.ok) or (self.serial_hub and self.serial_hub.ok))

    @property
    def error(self) -> str:
        if self.ok:
            return ''
        parts = []
        if self.mqtt_hub is not None and not self.mqtt_hub.ok:
            parts.append(f'mqtt: {self.mqtt_hub.status()["error"] or "disconnected"}')
        if self.serial_hub is not None and not self.serial_hub.ok:
            parts.append(f'serial: {self.serial_hub.error or "disconnected"}')
        return '; '.join(parts)

    def _choose_transport(self) -> str:
        mqtt_ready = bool(self.mqtt_hub is not None and self.mqtt_hub.ok)
        mqtt_device = bool(mqtt_ready and self.mqtt_hub.device_online)
        serial_ready = bool(self.serial_hub is not None and self.serial_hub.ok)

        if mqtt_device:
            return 'mqtt'
        if serial_ready:
            return 'serial'
        if mqtt_ready:
            return 'mqtt'
        return 'none'

    def update(self, level: int, observation: str = 'observable', reason: str = '', *, phone_fault: bool = False) -> str:
        ch = map_state_char(level, observation, phone_fault=phone_fault)
        now_mono = time.monotonic()
        with self._lock:
            chosen = self._choose_transport()
            prev_transport = self.active_transport
            if prev_transport == 'mqtt' and chosen == 'serial':
                self.failover_count += 1
            self.active_transport = chosen

            switched = chosen != prev_transport
            changed = ch != self.last_state

            if chosen == 'mqtt' and self.mqtt_hub is not None:
                if switched:
                    self.mqtt_hub.last_state = ''
                self.mqtt_hub.update(level, observation, reason, phone_fault=phone_fault)
            elif chosen == 'serial' and self.serial_hub is not None:
                if switched:
                    self.serial_hub.last_state = ''
                self.serial_hub.update(level, observation, reason, phone_fault=phone_fault)
                # Keep MQTT side synced if broker is up so ESP32 catches up immediately on Wi-Fi recovery
                if self.mqtt_hub is not None and self.mqtt_hub.ok:
                    self.mqtt_hub.update(level, observation, reason, phone_fault=phone_fault)

            if changed and chosen != 'none':
                self.last_state = ch
                if ch in ('C', 'D'):
                    self._pending_alert = dict(
                        sent_mono=now_mono,
                        sent_at=datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                        level=int(level),
                        state=ch,
                        reason=str(reason or ''),
                        acked_at='',
                        ack_after_s='',
                        transport=chosen,
                    )
                    self._history.append(self._pending_alert)
        return ch

    def _handle_ack(self, transport: str):
        cb_record = None
        with self._lock:
            if self._pending_alert is not None and not self._pending_alert['acked_at']:
                dt = max(0.0, time.monotonic() - self._pending_alert['sent_mono'])
                self._pending_alert['acked_at'] = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                self._pending_alert['ack_after_s'] = round(dt, 2)
                self._pending_alert['transport'] = transport
                cb_record = {k: self._pending_alert[k] for k in CSV_FIELDS_HW}
                _append_hw_csv(self.log_path, cb_record)
                self.ack_count += 1
        if cb_record is not None and self.on_ack is not None:
            try:
                self.on_ack(cb_record)
            except Exception:
                pass

    def self_test(self) -> bool:
        ok = False
        if self.mqtt_hub is not None and self.mqtt_hub.ok:
            ok = self.mqtt_hub.self_test() or ok
        if self.serial_hub is not None and self.serial_hub.ok:
            ok = self.serial_hub.self_test() or ok
        return ok

    def flush_unacked(self):
        with self._lock:
            for item in self._history:
                if not item.get('_flushed') and not item['acked_at']:
                    _append_hw_csv(self.log_path, item)
                    item['_flushed'] = True

    def status(self) -> dict:
        return dict(
            mode='dual',
            ok=self.ok,
            active_transport=self.active_transport,
            failover_count=self.failover_count,
            last_state=self.last_state,
            ack_count=self.ack_count,
            mqtt=self.mqtt_hub.status() if self.mqtt_hub is not None else None,
            serial=self.serial_hub.status() if self.serial_hub is not None else None,
            error=self.error,
        )

    def close(self):
        self.flush_unacked()
        if self.mqtt_hub is not None:
            self.mqtt_hub.close()
        if self.serial_hub is not None:
            # Avoid writing duplicate unacked CSV rows from the subordinate serial hub
            self.serial_hub._history.clear()
            self.serial_hub.close()


def create_hardware_hub(
    *,
    arduino_port: str | None = None,
    mqtt_broker: str | None = None,
    mqtt_port: int = 1883,
    mqtt_topic: str = 'childsafe/hub',
    mqtt_username: str = '',
    mqtt_password: str = '',
    log_path: str | Path | None = None,
    heartbeat_s: float = 3.0,
    on_ack: Callable[[dict], None] | None = None,
):
    """Build Serial-only, MQTT-only, or Dual-Mode (MQTT primary + Serial failover) caregiver hub."""
    port_str = str(arduino_port or '').strip()
    broker_str = str(mqtt_broker or '').strip()
    if not port_str and not broker_str:
        return None
    if port_str and not broker_str:
        return ArduinoHubNotifier(port_str, log_path=log_path, heartbeat_s=heartbeat_s, on_ack=on_ack)
    if broker_str and not port_str:
        return MqttCaregiverHub(
            broker_str,
            port=mqtt_port,
            topic_prefix=mqtt_topic,
            username=mqtt_username,
            password=mqtt_password,
            log_path=log_path,
            heartbeat_s=heartbeat_s,
            on_ack=on_ack,
        )
    # Dual-Mode: MQTT primary + USB-Serial automatic failover (unified deduplicated CSV log)
    mqtt_hub = MqttCaregiverHub(
        broker_str,
        port=mqtt_port,
        topic_prefix=mqtt_topic,
        username=mqtt_username,
        password=mqtt_password,
        log_path=log_path,
        heartbeat_s=heartbeat_s,
        manage_log=False,
    )
    serial_hub = ArduinoHubNotifier(
        port_str,
        log_path=log_path,
        heartbeat_s=heartbeat_s,
        manage_log=False,
    )
    return DualModeCaregiverHub(mqtt_hub=mqtt_hub, serial_hub=serial_hub, log_path=log_path, on_ack=on_ack)
