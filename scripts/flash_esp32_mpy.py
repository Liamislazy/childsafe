"""Flash ChildSafe MicroPython dual-mode firmware (main.py + hub_config.json) onto ESP32 over USB-Serial.

    # Flash USB-Serial-ready firmware (auto-detects CP210x COM port)
    python scripts/flash_esp32_mpy.py --port auto

    # Flash Dual-Mode Wi-Fi MQTT + USB-Serial firmware
    python scripts/flash_esp32_mpy.py --port COM7 --wifi-ssid "MyWiFi" --wifi-pass "secret" --mqtt-host 192.168.50.249

Requires only `pyserial` (no Arduino IDE or mpremote needed). Never prints Wi-Fi or MQTT passwords.
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from childsafe.hardware.arduino_hub import detect_arduino_port

FIRMWARE_PATH = ROOT / 'hardware' / 'esp32_caregiver_hub_mpy' / 'main.py'


def _enter_raw_repl(ser, timeout: float = 6.0):
    buf = b''
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        ser.write(b'\x03')
        time.sleep(0.2)
        chunk = ser.read_all()
        if chunk:
            buf += chunk
            if b'>>>' in buf:
                break
    if b'>>>' not in buf:
        raise RuntimeError(f'Could not reach MicroPython REPL (tail={buf[-120:]!r})')
    ser.write(b'\x01')  # Ctrl-A: Raw REPL
    time.sleep(0.25)
    ser.read_all()


def _exec_raw(ser, code: str, timeout: float = 10.0) -> str:
    ser.write(code.encode('utf-8'))
    ser.write(b'\x04')  # Ctrl-D: execute
    out = b''
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        chunk = ser.read_all()
        if chunk:
            out += chunk
            if out.count(b'\x04') >= 2:
                break
        time.sleep(0.05)
    text = out.decode('utf-8', errors='replace')
    parts = text.split('\x04')
    if len(parts) >= 2 and parts[1].strip():
        raise RuntimeError(f'ESP32 execution error:\n{parts[1].strip()}')
    return parts[0]


def _upload_bytes(ser, remote_name: str, data: bytes, chunk_size: int = 384):
    _exec_raw(ser, f'import binascii\nf = open({remote_name!r}, "wb")\n')
    for off in range(0, len(data), chunk_size):
        b64 = base64.b64encode(data[off:off + chunk_size]).decode('ascii')
        _exec_raw(ser, f'f.write(binascii.a2b_base64({b64!r}))\n')
    _exec_raw(ser, 'f.close()\n')
    res = _exec_raw(ser, f'import os; print(os.stat({remote_name!r})[6])\n')
    written = int(res.replace('OK', '').strip().splitlines()[-1])
    if written != len(data):
        raise RuntimeError(f'Size mismatch for {remote_name}: wrote {written}, expected {len(data)}')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--port', default='auto', help='COM port (e.g. COM7 or auto)')
    ap.add_argument('--baud', type=int, default=115200)
    ap.add_argument('--firmware', type=Path, default=FIRMWARE_PATH)
    ap.add_argument('--wifi-ssid', default='', help='optional 2.4 GHz LAN Wi-Fi SSID (blank = USB-Serial only)')
    ap.add_argument('--wifi-pass', default='', help='optional Wi-Fi password')
    ap.add_argument('--mqtt-host', default='192.168.50.249', help='laptop LAN IPv4 running ChildSafe MQTT broker')
    ap.add_argument('--mqtt-port', type=int, default=1883)
    ap.add_argument('--mqtt-prefix', default='childsafe/hub')
    ap.add_argument('--mqtt-username', default='')
    ap.add_argument('--mqtt-password', default='')
    ap.add_argument('--device-id', default='childsafe-esp32-hub-1')
    ap.add_argument('--buzzer-active-high', action='store_true', help='set if buzzer module triggers on HIGH instead of LOW')
    ap.add_argument('--no-test', action='store_true', help='skip post-flash live PONG/LED/OLED smoke check')
    args = ap.parse_args()

    try:
        import serial
    except ImportError as exc:
        raise SystemExit('pyserial is required (uv pip install pyserial)') from exc

    port = detect_arduino_port() if args.port.lower() == 'auto' else args.port
    if not port:
        raise SystemExit('No ESP32/CP210x COM port found; check USB cable or pass --port COMx')
    if not args.firmware.is_file():
        raise SystemExit(f'Firmware file not found: {args.firmware}')

    cfg = {
        'wifi_ssid': args.wifi_ssid,
        'wifi_password': args.wifi_pass,
        'mqtt_host': args.mqtt_host,
        'mqtt_port': int(args.mqtt_port),
        'mqtt_username': args.mqtt_username,
        'mqtt_password': args.mqtt_password,
        'mqtt_prefix': args.mqtt_prefix,
        'device_id': args.device_id,
        'buzzer_active_low': not args.buzzer_active_high,
    }
    fw_bytes = args.firmware.read_bytes()
    cfg_bytes = json.dumps(cfg, indent=2).encode('utf-8')

    print(f'Connecting to ESP32 on {port} ({args.baud} baud)...')
    ser = serial.Serial(port, args.baud, timeout=0.25, write_timeout=1.0)
    try:
        _enter_raw_repl(ser)
        print(f'Uploading main.py ({len(fw_bytes)} bytes)...')
        _upload_bytes(ser, 'main.py', fw_bytes)
        print(f'Uploading hub_config.json ({len(cfg_bytes)} bytes, wifi_configured={bool(args.wifi_ssid)})...')
        _upload_bytes(ser, 'hub_config.json', cfg_bytes)

        # Exit raw REPL (Ctrl-B) and soft-reset (Ctrl-D) so main.py boots cleanly
        ser.write(b'\x02')
        time.sleep(0.15)
        ser.write(b'\x04')

        boot_lines = []
        ready = False
        deadline = time.monotonic() + 6.0
        while time.monotonic() < deadline:
            line = ser.readline().decode('utf-8', errors='replace').strip()
            if line:
                boot_lines.append(line)
                print('  [ESP32]', line)
                if line.startswith('READY:'):
                    ready = True
                    break
        if not ready:
            raise RuntimeError(f'ESP32 did not emit READY banner after flash: {boot_lines}')

        if not args.no_test:
            print('Running live PONG + LED/OLED/Buzzer protocol smoke check...')
            ser.write(b'H\n')
            ser.flush()
            pong = False
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                line = ser.readline().decode('utf-8', errors='replace').strip()
                if line:
                    print('  [ESP32]', line)
                    if line == 'PONG':
                        pong = True
                        break
            if not pong:
                raise RuntimeError('ESP32 did not reply PONG to heartbeat H')
            for ch, label, pause in [('N', 'NORMAL (Green)', 0.9), ('C', 'CAUTION (Yellow+beep)', 0.9), ('D', 'DANGER (Red+pulse)', 0.7), ('U', 'UNOBSERVABLE (safe idle)', 0.4)]:
                print(f'  -> Sending {ch}: {label}')
                ser.write((ch + '\n').encode('ascii'))
                ser.flush()
                time.sleep(pause)
            print('LIVE_HARDWARE_SMOKE_OK')
    finally:
        ser.close()


if __name__ == '__main__':
    main()
