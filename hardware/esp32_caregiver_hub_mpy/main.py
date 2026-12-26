"""ChildSafe Dual-Mode Caregiver Alert Hub — MicroPython Firmware for ESP32 (v1.29+).

Matches real hardware wiring in ChildSafe.pdf (Ban lap thu 01 — ESP32 LuaNode32 30-pin):
  - GPIO 25 : Green LED  (220 ohm -> GND) — NORMAL & OBSERVABLE only
  - GPIO 26 : Yellow LED (220 ohm -> GND) — CAUTION solid, UNOBSERVABLE 1 Hz blink
  - GPIO 27 : Red LED    (220 ohm -> GND) — DANGER solid
  - GPIO 33 : Active-LOW Buzzer (Pin.OPEN_DRAIN + Pin.PULL_UP: 0 = ON, 1 = OFF/released)
  - GPIO 32 : Physical ACK Push Button (auto-learns idle level at boot; debounced 50 ms)
  - GPIO 21/22 : OLED 0.96" SSD1306 I2C (addr 0x3C / 0x3D)

Dual-Mode Transport (concurrent, non-blocking):
  - Primary : Local LAN Wi-Fi MQTT (`umqtt.simple`, configured in /hub_config.json)
              Topics: <prefix>/cmd, <prefix>/ack, <prefix>/status (LWT), <prefix>/telemetry
  - Backup  : USB-Serial 115200 baud (`N/U/C/D/F/H/T`, replies `READY:...`, `ACK`, `PONG`,
              `SELFTEST:OK`, `WATCHDOG_TIMEOUT`)

Safety invariants:
  - Starts in 'U' (UNOBSERVABLE); Green LED is NEVER lit unless host sends 'N' within 10 s.
  - 10-second host watchdog across both MQTT and USB-Serial.
  - Physical ACK button immediately mutes buzzer locally and reports ACK over both transports.
  - `try ... finally` always releases GPIO 33 (buzzer OFF) on any reset or Ctrl-C.
"""
import framebuf
import json
from machine import I2C, Pin
import network
import select
import sys
from time import sleep_ms, ticks_add, ticks_diff, ticks_ms

try:
    from umqtt.simple import MQTTClient
except ImportError:
    MQTTClient = None

# Exact pinout matching ChildSafe.pdf (Ban lap thu 01) & ChildSafeBlink/main.py
PIN_LED_GREEN = 25
PIN_LED_YELLOW = 26
PIN_LED_RED = 27
PIN_BUZZER = 33
PIN_BTN_ACK = 32
PIN_OLED_SDA = 21
PIN_OLED_SCL = 22

WATCHDOG_MS = 10000
DEBOUNCE_MS = 50
WIFI_RETRY_MS = 10000
MQTT_RETRY_MS = 5000
MQTT_PING_MS = 10000
OLED_REFRESH_MS = 200

DEFAULT_CONFIG = {
    "wifi_ssid": "",
    "wifi_password": "",
    "mqtt_host": "192.168.50.249",
    "mqtt_port": 1883,
    "mqtt_username": "",
    "mqtt_password": "",
    "mqtt_prefix": "childsafe/hub",
    "device_id": "childsafe-esp32-hub-1",
    "buzzer_active_low": True,
}


def load_config():
    cfg = dict(DEFAULT_CONFIG)
    try:
        with open("hub_config.json", "r") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            cfg.update(data)
    except Exception:
        pass
    return cfg


class OledDisplay:
    """Zero-dependency 128x64 SSD1306 I2C driver using MicroPython built-in framebuf."""

    def __init__(self):
        self.bus = None
        self.addr = None
        self.buf = bytearray(1024)
        self.fb = framebuf.FrameBuffer(self.buf, 128, 64, framebuf.MONO_VLSB)
        self._last_sig = None
        try:
            bus = I2C(0, sda=Pin(PIN_OLED_SDA), scl=Pin(PIN_OLED_SCL), freq=100000)
            found = bus.scan()
            addr = 0x3C if 0x3C in found else (0x3D if 0x3D in found else None)
            if addr is None:
                return
            bus.writeto(addr, bytes([
                0x00, 0xAE, 0xD5, 0x80, 0xA8, 0x3F, 0xD3, 0x00, 0x40, 0x8D, 0x14,
                0x20, 0x00, 0xA1, 0xC8, 0xDA, 0x12, 0x81, 0x7F, 0xD9, 0xF1,
                0xDB, 0x30, 0xA4, 0xA6, 0x21, 0x00, 0x7F, 0x22, 0x00, 0x07, 0xAF,
            ]))
            self.bus = bus
            self.addr = addr
        except OSError:
            self.bus = None

    @property
    def ok(self):
        return self.bus is not None

    def flush(self):
        if self.bus is None:
            return
        try:
            self.bus.writeto(self.addr, bytes([0x00, 0x21, 0x00, 0x7F, 0x22, 0x00, 0x07]))
            for off in range(0, 1024, 128):
                self.bus.writeto(self.addr, b"\x40" + self.buf[off:off + 128])
        except OSError:
            self.bus = None

    def render(self, mode_tag, title, detail, led_states, ack_seq, src_tag):
        if self.bus is None:
            return
        sig = (mode_tag, title, detail, led_states, ack_seq, src_tag)
        if sig == self._last_sig:
            return
        self._last_sig = sig
        fb = self.fb
        fb.fill(0)
        # Top header bar: left "ChildSafe", right mode tag (zero overlap)
        fb.text("ChildSafe", 0, 0, 1)
        tag = str(mode_tag)[:6]
        fb.text(tag, max(76, 128 - len(tag) * 8), 0, 1)
        fb.hline(0, 10, 128, 1)
        # Centered status title & detail
        t = title[:16]
        fb.text(t, max(0, (128 - len(t) * 8) // 2), 15, 1)
        d = detail[:16]
        fb.text(d, max(0, (128 - len(d) * 8) // 2), 26, 1)
        # Three LED indicator boxes aligned cleanly above "XANH  VANG  DO"
        for x, active in zip((12, 54, 96), led_states):
            fb.rect(x, 39, 20, 8, 1, bool(active))
        fb.text("XANH", 6, 52, 1)
        fb.text("VANG", 48, 52, 1)
        fb.text("DO", 98, 52, 1)
        self.flush()


class CaregiverHub:
    def __init__(self, cfg):
        self.cfg = cfg
        self.led_g = Pin(PIN_LED_GREEN, Pin.OUT, value=0)
        self.led_y = Pin(PIN_LED_YELLOW, Pin.OUT, value=0)
        self.led_r = Pin(PIN_LED_RED, Pin.OUT, value=0)
        self.buzzer_active_low = bool(cfg.get("buzzer_active_low", True))
        if self.buzzer_active_low:
            self.buzzer = Pin(PIN_BUZZER, Pin.OPEN_DRAIN, Pin.PULL_UP, value=1)
        else:
            self.buzzer = Pin(PIN_BUZZER, Pin.OUT, value=0)

        # Auto-learn idle logic level of ACK button module on GPIO 32 (supports active-LOW or active-HIGH)
        self.btn = Pin(PIN_BTN_ACK, Pin.IN, Pin.PULL_UP)
        sleep_ms(10)
        self.btn_idle = self.btn.value()
        self.btn_last_raw = self.btn_idle
        self.btn_stable = self.btn_idle
        self.btn_change_ms = ticks_ms()

        self.oled = OledDisplay()

        prefix = str(cfg.get("mqtt_prefix") or "childsafe/hub").strip("/")
        self.topic_cmd = (prefix + "/cmd").encode()
        self.topic_status = (prefix + "/status").encode()
        self.topic_ack = (prefix + "/ack").encode()
        self.topic_telemetry = (prefix + "/telemetry").encode()
        self.device_id = str(cfg.get("device_id") or "childsafe-esp32-hub-1")

        self.wifi_ssid = str(cfg.get("wifi_ssid") or "").strip()
        self.wifi_password = str(cfg.get("wifi_password") or "")
        self.mqtt_host = str(cfg.get("mqtt_host") or "").strip()
        self.mqtt_port = int(cfg.get("mqtt_port") or 1883)
        self.mqtt_username = str(cfg.get("mqtt_username") or "")
        self.mqtt_password = str(cfg.get("mqtt_password") or "")

        self.wlan = None
        self.mqtt = None
        self.mqtt_ok = False
        self.last_wifi_try = ticks_add(ticks_ms(), -WIFI_RETRY_MS)
        self.last_mqtt_try = ticks_add(ticks_ms(), -MQTT_RETRY_MS)
        self.last_mqtt_ping = ticks_ms()

        # Safe default state: NEVER Green until host explicitly sends 'N'
        self.state = "U"
        self.reason = ""
        self.source = "USB"
        self.danger_muted = False
        self.watchdog_tripped = False
        self.host_seen = False
        self.last_host_ms = ticks_ms()
        self.caution_beep_until = 0
        self.ack_seq = 0
        self.last_oled_ms = 0
        self._led_states = (0, 0, 0)

        self._poll = select.poll()
        self._poll.register(sys.stdin, select.POLLIN)

    def set_buzzer(self, on):
        if self.buzzer_active_low:
            self.buzzer.value(0 if on else 1)
        else:
            self.buzzer.value(1 if on else 0)

    def set_leds(self, g, y, r):
        self.led_g.value(1 if g else 0)
        self.led_y.value(1 if y else 0)
        self.led_r.value(1 if r else 0)
        self._led_states = (1 if g else 0, 1 if y else 0, 1 if r else 0)

    def publish_telemetry(self, event_name):
        if not self.mqtt_ok or self.mqtt is None:
            return
        try:
            rssi = self.wlan.status("rssi") if (self.wlan and self.wlan.isconnected()) else 0
            body = json.dumps({
                "event": event_name,
                "state": self.state,
                "rssi": rssi,
                "uptime_ms": ticks_ms(),
                "acks": self.ack_seq,
            }).encode()
            self.mqtt.publish(self.topic_telemetry, body, retain=False, qos=0)
        except Exception:
            self._drop_mqtt()

    def self_test(self):
        self.set_buzzer(False)
        self.set_leds(1, 0, 0)
        self.oled.render("[TEST]", "KIEM TRA MACH", "LED XANH", (1, 0, 0), self.ack_seq, "SELF")
        sleep_ms(160)
        self.set_leds(0, 1, 0)
        self.oled.render("[TEST]", "KIEM TRA MACH", "LED VANG", (0, 1, 0), self.ack_seq, "SELF")
        sleep_ms(160)
        self.set_leds(0, 0, 1)
        self.oled.render("[TEST]", "KIEM TRA MACH", "LED DO + COI", (0, 0, 1), self.ack_seq, "SELF")
        self.set_buzzer(True)
        sleep_ms(100)
        self.set_buzzer(False)
        sleep_ms(120)
        self.set_leds(0, 0, 0)
        print("SELFTEST:OK")
        self.publish_telemetry("selftest_ok")

    def apply_command(self, cmd, source, reason_text=""):
        if cmd in ("\r", "\n", " ", "\t", ""):
            return
        now = ticks_ms()
        self.last_host_ms = now
        self.host_seen = True
        self.watchdog_tripped = False
        self.source = source

        if reason_text:
            self.reason = str(reason_text)[:32]
        elif cmd in ("N", "G", "U"):
            self.reason = ""

        if cmd in ("N", "G", "U"):
            self.state = cmd
            self.danger_muted = False
            self.caution_beep_until = 0
            self.set_buzzer(False)
        elif cmd == "C":
            if self.state not in ("C", "D"):
                self.caution_beep_until = ticks_add(now, 100)
            self.state = "C"
        elif cmd == "D":
            if self.state != "D":
                self.danger_muted = False
            self.state = "D"
        elif cmd == "F":
            self.state = "F"
            self.danger_muted = False
            self.caution_beep_until = 0
        elif cmd == "H":
            print("PONG")
            self.publish_telemetry("pong")
        elif cmd == "T":
            self.self_test()

    def _on_mqtt_msg(self, topic, msg):
        try:
            text = msg.decode("utf-8").strip()
        except Exception:
            return
        if not text:
            return
        if text.startswith("{"):
            try:
                obj = json.loads(text)
                st = str(obj.get("state") or "")
                if st:
                    self.apply_command(st[0], "MQTT", str(obj.get("reason") or ""))
            except Exception:
                pass
        else:
            self.apply_command(text[0], "MQTT", "")

    def _drop_mqtt(self):
        self.mqtt_ok = False
        if self.mqtt is not None:
            try:
                self.mqtt.sock.close()
            except Exception:
                pass
            self.mqtt = None

    def maintain_network(self, now):
        if not self.wifi_ssid or MQTTClient is None or not self.mqtt_host:
            return
        if self.wlan is None:
            self.wlan = network.WLAN(network.STA_IF)
            self.wlan.active(True)
        if not self.wlan.isconnected():
            self._drop_mqtt()
            if ticks_diff(now, self.last_wifi_try) >= WIFI_RETRY_MS:
                self.last_wifi_try = now
                try:
                    self.wlan.connect(self.wifi_ssid, self.wifi_password)
                except OSError:
                    pass
            return

        if self.mqtt_ok and self.mqtt is not None:
            try:
                self.mqtt.check_msg()
                if ticks_diff(now, self.last_mqtt_ping) >= MQTT_PING_MS:
                    self.last_mqtt_ping = now
                    self.mqtt.ping()
            except Exception:
                self._drop_mqtt()
            return

        if ticks_diff(now, self.last_mqtt_try) < MQTT_RETRY_MS:
            return
        self.last_mqtt_try = now
        try:
            client = MQTTClient(
                self.device_id,
                self.mqtt_host,
                port=self.mqtt_port,
                user=(self.mqtt_username or None),
                password=(self.mqtt_password or None),
                keepalive=15,
            )
            lwt = json.dumps({"status": "offline", "device": self.device_id}).encode()
            client.set_last_will(self.topic_status, lwt, retain=True, qos=1)
            client.set_callback(self._on_mqtt_msg)
            client.connect()
            client.subscribe(self.topic_cmd, qos=1)
            ip_str = self.wlan.ifconfig()[0]
            online = json.dumps({
                "status": "online",
                "device": self.device_id,
                "ip": ip_str,
                "fw": "CHILDSAFE_ESP32_MPY_V2",
                "oled": self.oled.ok,
            }).encode()
            client.publish(self.topic_status, online, retain=True, qos=1)
            self.mqtt = client
            self.mqtt_ok = True
            self.last_mqtt_ping = now
            print("MQTT:CONNECTED ip=" + ip_str)
        except Exception:
            self._drop_mqtt()

    def check_serial(self):
        # Non-blocking read of all pending USB-Serial command chars
        for _ in range(16):
            if not self._poll.poll(0):
                break
            ch = sys.stdin.read(1)
            if not ch:
                break
            self.apply_command(ch, "USB", "")

    def check_ack_button(self, now):
        raw = self.btn.value()
        if raw != self.btn_last_raw:
            self.btn_change_ms = now
            self.btn_last_raw = raw
        if ticks_diff(now, self.btn_change_ms) >= DEBOUNCE_MS and raw != self.btn_stable:
            self.btn_stable = raw
            if self.btn_stable != self.btn_idle:
                # Button pressed: mute buzzer immediately and report ACK on BOTH USB-Serial and MQTT
                self.danger_muted = True
                self.caution_beep_until = 0
                self.set_buzzer(False)
                self.ack_seq += 1
                print("ACK")
                if self.mqtt_ok and self.mqtt is not None:
                    try:
                        body = json.dumps({
                            "event": "ack",
                            "transport": "mqtt",
                            "state": self.state,
                            "seq": self.ack_seq,
                            "uptime_ms": now,
                        }).encode()
                        self.mqtt.publish(self.topic_ack, body, retain=False, qos=0)
                    except Exception:
                        self._drop_mqtt()

    def update_outputs(self, now):
        if ticks_diff(now, self.last_host_ms) > WATCHDOG_MS:
            if not self.watchdog_tripped:
                self.watchdog_tripped = True
                print("WATCHDOG_TIMEOUT")
                self.publish_telemetry("watchdog_timeout")
            phase = ((now // 500) % 2) == 0
            self.set_leds(0, 1 if phase else 0, 0 if phase else 1)
            self.set_buzzer(False)
        elif self.state in ("N", "G"):
            self.set_leds(1, 0, 0)
            self.set_buzzer(False)
        elif self.state == "U":
            blink = ((now // 500) % 2) == 0
            self.set_leds(0, 1 if blink else 0, 0)
            self.set_buzzer(False)
        elif self.state == "C":
            self.set_leds(0, 1, 0)
            beep = self.caution_beep_until != 0 and ticks_diff(self.caution_beep_until, now) > 0
            self.set_buzzer(beep)
        elif self.state == "D":
            pulse = ((now // 250) % 2) == 0
            self.set_leds(0, 0, 1)
            self.set_buzzer((not self.danger_muted) and pulse)
        elif self.state == "F":
            alt = ((now // 350) % 2) == 0
            self.set_leds(0, 1 if alt else 0, 0 if alt else 1)
            self.set_buzzer(False)
        else:
            self.set_leds(0, 0, 0)
            self.set_buzzer(False)

        if self.oled.ok and ticks_diff(now, self.last_oled_ms) >= OLED_REFRESH_MS:
            self.last_oled_ms = now
            mode_tag = "[MQTT]" if self.mqtt_ok else "[USB]"
            if self.watchdog_tripped:
                title = "CHO KET NOI" if not self.host_seen else "MAT KET NOI"
                detail = "Cam USB / Wi-Fi"
            elif self.state == "D":
                title = "DA TAT COI" if self.danger_muted else "NGUY HIEM!"
                detail = ("Da xac nhan #" + str(self.ack_seq)) if self.danger_muted else (self.reason or "Bam nut ACK")
            elif self.state == "C":
                title = "CHU Y"
                detail = self.reason or "Kiem tra ngay"
            elif self.state == "N":
                title = "BINH THUONG"
                detail = "Dang quan sat"
            elif self.state == "G":
                title = "BINH THUONG"
                detail = "Quan sat han che"
            elif self.state == "F":
                title = "LOI MANG DT"
                detail = "Du phong tai cho"
            else:
                title = "CHUA QUAN SAT"
                detail = "Khong thay mat"
            self.oled.render(mode_tag, title, detail, self._led_states, self.ack_seq, self.source)

    def run(self):
        try:
            self.self_test()
            self.last_host_ms = ticks_ms()
            print("READY:CHILDSAFE_ESP32_HUB_V2 oled=" + ("1" if self.oled.ok else "0") + " btn_idle=" + str(self.btn_idle))
            while True:
                self.check_serial()
                now = ticks_ms()
                self.maintain_network(now)
                self.check_ack_button(now)
                self.update_outputs(now)
                sleep_ms(15)
        finally:
            self.set_buzzer(False)
            self.set_leds(0, 0, 0)
            self._drop_mqtt()


def main():
    hub = CaregiverHub(load_config())
    hub.run()


if __name__ == "__main__":
    main()
