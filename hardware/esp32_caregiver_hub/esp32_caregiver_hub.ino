/*
 * ChildSafe Dual-Mode Caregiver Alert Hub (ESP32 DevKit V1 — Local LAN MQTT + USB-Serial Failover)
 *
 * Designed for ChildSafe (ViSEF 2026-2027) on ESP32-WROOM-32 DevKit V1 (30-pin CP2102, 3.3V GPIO).
 * Sits at the caregiver's desk/kitchen (away from the child):
 *   - Primary channel  : Local LAN Wi-Fi MQTT (no cloud / no internet required; connects to ChildSafe's
 *                        built-in local broker `--mqtt-broker auto` or local Mosquitto on port 1883).
 *   - Backup channel   : USB-Serial (115200 baud, 8N1) — always active concurrently; never blocked by
 *                        Wi-Fi or MQTT reconnect attempts, so plugging into the laptop works immediately.
 *   - Local safety     : 10-second host watchdog (warns caregiver if laptop stops sending heartbeats) and
 *                        debounced physical ACK button that mutes the buzzer instantly and reports ACK
 *                        over both MQTT and USB-Serial.
 *
 * Libraries required in Arduino IDE (Board: "ESP32 Dev Module"):
 *   - Built-in: WiFi.h
 *   - Install via Library Manager: "PubSubClient" by Nick O'Leary
 *   - Optional OLED (#define ENABLE_OLED 1): "Adafruit SSD1306" + "Adafruit GFX Library"
 *
 * Safe GPIO Wiring (matches ChildSafe.pdf Ban lap thu 01 — ESP32 LuaNode32 30-pin):
 *   GPIO 25 -> 220 ohm -> Green LED  -> GND   (NORMAL & OBSERVABLE only)
 *   GPIO 26 -> 220 ohm -> Yellow LED -> GND   (CAUTION solid, UNOBSERVABLE 1 Hz blink)
 *   GPIO 27 -> 220 ohm -> Red LED    -> GND   (DANGER solid)
 *   GPIO 33 -> Active Buzzer Module I/O       (3.3V-5V active-LOW module; open-drain when BUZZER_ACTIVE_LOW=1)
 *   GPIO 32 -> Push Button -> GND             (Physical "ACK / Da xu ly", idle level auto-detected)
 *   OLED 0.96" I2C SSD1306: SDA -> GPIO 21, SCL -> GPIO 22, VCC -> 3V3, GND -> GND (addr 0x3C)
 *
 * Protocol (identical semantics over MQTT `<prefix>/cmd` and USB-Serial 115200 baud):
 *   'N' : Normal & observable (Green ON, buzzer OFF)
 *   'U' : Unobservable / camera occluded (Green OFF, Yellow slow blink, buzzer OFF)
 *   'C' : Caution (Yellow ON, 100 ms non-blocking beep on entry)
 *   'D' : Danger (Red ON + pulsed buzzer until cleared or ACK pressed)
 *   'F' : Phone Push network fault (Yellow/Red alternating blink, buzzer OFF)
 *   'H' : Host heartbeat (resets 10 s watchdog, replies PONG)
 *   'T' : Hardware self-test (cycles LEDs + short beep)
 *
 * MQTT Topics (default prefix "childsafe/hub"):
 *   Subscribes : childsafe/hub/cmd       (1-char 'N'/'U'/'C'/'D'/'F'/'H'/'T' or JSON {"state":"D","reason":"..."})
 *   Publishes  : childsafe/hub/status    (retained online/offline LWT JSON)
 *                childsafe/hub/ack       (JSON when caregiver presses GPIO 33 ACK button)
 *                childsafe/hub/telemetry (JSON on PONG / WATCHDOG_TIMEOUT / SELFTEST)
 */

#include <Arduino.h>
#include <WiFi.h>
#include <PubSubClient.h>

// ===================== USER CONFIGURATION =====================
// Leave WIFI_SSID empty ("") to run in USB-Serial-only mode.
const char* WIFI_SSID       = "TEN_WIFI_NOI_BO";
const char* WIFI_PASSWORD   = "MAT_KHAU_WIFI";

// Local LAN IP of the laptop running ChildSafe (`ipconfig` -> IPv4 Address, e.g. 192.168.1.25)
const char* MQTT_HOST       = "192.168.1.100";
const uint16_t MQTT_PORT    = 1883;
const char* MQTT_USERNAME   = "";              // optional; leave empty if broker has no auth
const char* MQTT_PASSWORD   = "";              // optional
const char* MQTT_PREFIX     = "childsafe/hub"; // must match --mqtt-topic on ChildSafe
const char* DEVICE_ID       = "childsafe-esp32-hub-1";

// Hardware options (aligned with ChildSafe.pdf Ban lap thu 01)
#define BUZZER_ACTIVE_LOW   1   // 1 = active-LOW module on GPIO 33 (open-drain safe); 0 = active-HIGH
#define PASSIVE_BUZZER      0   // Set to 1 if using a passive piezo buzzer (uses tone/noTone)
#define ENABLE_OLED         1   // 1 = 0.96" I2C SSD1306 OLED wired to GPIO21/22 (addr 0x3C)
// ==============================================================

#if ENABLE_OLED
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
static Adafruit_SSD1306 oled(128, 64, &Wire, -1);
static bool oledReady = false;
#endif

// Safe non-strapping GPIOs matching ChildSafe.pdf (Ban lap thu 01)
const uint8_t PIN_LED_GREEN  = 25;
const uint8_t PIN_LED_YELLOW = 26;
const uint8_t PIN_LED_RED    = 27;
const uint8_t PIN_BUZZER     = 33;
const uint8_t PIN_BTN_ACK    = 32;

const unsigned int BUZZ_FREQ_HZ       = 2600;
const unsigned long WATCHDOG_MS       = 10000UL;
const unsigned long DEBOUNCE_MS       = 50UL;
const unsigned long WIFI_RETRY_MS     = 10000UL;
const unsigned long MQTT_RETRY_MS     = 5000UL;
const unsigned long OLED_REFRESH_MS   = 250UL;

WiFiClient wifiClient;
PubSubClient mqtt(wifiClient);

// Pre-built topic buffers
char topicCmd[96];
char topicStatus[96];
char topicAck[96];
char topicTelemetry[96];

// Hub state
char currentState = 'U';            // Safe default: NEVER Green until host confirms observable NORMAL
char lastSource[8] = "NONE";        // "MQTT", "USB", or "NONE"
char lastReason[64] = "";
bool dangerMuted = false;
bool watchdogTripped = false;
unsigned long lastHostMs = 0;
unsigned long cautionBeepUntilMs = 0;
unsigned long ackSeq = 0;

// Button debounce state
unsigned long lastBtnChangeMs = 0;
int lastBtnRaw = HIGH;
int stableBtn = HIGH;

// Non-blocking reconnect timers
unsigned long lastWifiAttemptMs = 0;
unsigned long lastMqttAttemptMs = 0;
unsigned long lastOledMs = 0;
bool wifiConfigured = false;

void setBuzzer(bool on) {
#if PASSIVE_BUZZER
  if (on) {
    tone(PIN_BUZZER, BUZZ_FREQ_HZ);
  } else {
    noTone(PIN_BUZZER);
  }
#else
  #if BUZZER_ACTIVE_LOW
    digitalWrite(PIN_BUZZER, on ? LOW : HIGH);
  #else
    digitalWrite(PIN_BUZZER, on ? HIGH : LOW);
  #endif
#endif
}

void setLeds(bool g, bool y, bool r) {
  digitalWrite(PIN_LED_GREEN, g ? HIGH : LOW);
  digitalWrite(PIN_LED_YELLOW, y ? HIGH : LOW);
  digitalWrite(PIN_LED_RED, r ? HIGH : LOW);
}

void publishTelemetry(const char* eventName) {
  if (!mqtt.connected()) return;
  char buf[160];
  snprintf(
      buf, sizeof(buf),
      "{\"event\":\"%s\",\"state\":\"%c\",\"rssi\":%d,\"uptime_ms\":%lu,\"acks\":%lu}",
      eventName, currentState, (int)WiFi.RSSI(), millis(), ackSeq);
  mqtt.publish(topicTelemetry, buf, false);
}

void runSelfTest() {
  setBuzzer(false);
  setLeds(true, false, false); delay(160);
  setLeds(false, true, false); delay(160);
  setLeds(false, false, true);
  setBuzzer(true); delay(120);
  setBuzzer(false); delay(120);
  setLeds(false, false, false);
  Serial.println(F("SELFTEST:OK"));
  publishTelemetry("selftest_ok");
}

// Tiny zero-dependency JSON string field extractor (avoids ArduinoJson dependency)
bool extractJsonString(const char* json, const char* key, char* out, size_t outCap) {
  if (!json || !key || !out || outCap == 0) return false;
  char pattern[40];
  snprintf(pattern, sizeof(pattern), "\"%s\"", key);
  const char* p = strstr(json, pattern);
  if (!p) return false;
  p += strlen(pattern);
  while (*p == ' ' || *p == '\t' || *p == ':') p++;
  if (*p != '"') return false;
  p++;
  size_t i = 0;
  while (*p && *p != '"' && i + 1 < outCap) {
    if (*p == '\\' && *(p + 1)) p++;
    out[i++] = *p++;
  }
  out[i] = '\0';
  return i > 0;
}

void applyCommand(char cmd, const char* source, const char* reasonText) {
  if (cmd == '\r' || cmd == '\n' || cmd == ' ') return;
  unsigned long now = millis();
  lastHostMs = now;
  watchdogTripped = false;
  strncpy(lastSource, source, sizeof(lastSource) - 1);
  lastSource[sizeof(lastSource) - 1] = '\0';

  if (reasonText && reasonText[0] != '\0') {
    strncpy(lastReason, reasonText, sizeof(lastReason) - 1);
    lastReason[sizeof(lastReason) - 1] = '\0';
  } else if (cmd == 'N' || cmd == 'G' || cmd == 'U') {
    lastReason[0] = '\0';
  }

  switch (cmd) {
    case 'N':
    case 'G':
    case 'U':
      currentState = cmd;
      dangerMuted = false;
      cautionBeepUntilMs = 0;
      setBuzzer(false);
      break;
    case 'C':
      if (currentState != 'C' && currentState != 'D') {
        cautionBeepUntilMs = now + 100UL;
      }
      currentState = 'C';
      break;
    case 'D':
      if (currentState != 'D') {
        dangerMuted = false;
      }
      currentState = 'D';
      break;
    case 'F':
      currentState = 'F';
      dangerMuted = false;
      cautionBeepUntilMs = 0;
      break;
    case 'H':
      Serial.println(F("PONG"));
      publishTelemetry("pong");
      break;
    case 'T':
      runSelfTest();
      break;
    default:
      break;
  }
}

void onMqttMessage(char* topic, byte* payload, unsigned int length) {
  if (length == 0) return;
  char msg[256];
  size_t copyLen = (length < sizeof(msg) - 1) ? length : (sizeof(msg) - 1);
  memcpy(msg, payload, copyLen);
  msg[copyLen] = '\0';

  // Trim leading spaces
  const char* p = msg;
  while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') p++;
  if (*p == '{') {
    char st[8] = "";
    char reason[64] = "";
    if (extractJsonString(p, "state", st, sizeof(st))) {
      extractJsonString(p, "reason", reason, sizeof(reason));
      applyCommand(st[0], "MQTT", reason);
    }
  } else if (*p != '\0') {
    applyCommand(*p, "MQTT", "");
  }
}

void maintainNetwork(unsigned long now) {
  if (!wifiConfigured) return;

  if (WiFi.status() != WL_CONNECTED) {
    if (now - lastWifiAttemptMs >= WIFI_RETRY_MS) {
      lastWifiAttemptMs = now;
      WiFi.disconnect(false);
      WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    }
    return;
  }

  if (mqtt.connected()) {
    mqtt.loop();
    return;
  }

  if (now - lastMqttAttemptMs < MQTT_RETRY_MS) return;
  lastMqttAttemptMs = now;

  char lwtPayload[96];
  snprintf(lwtPayload, sizeof(lwtPayload), "{\"status\":\"offline\",\"device\":\"%s\"}", DEVICE_ID);

  bool ok = false;
  if (MQTT_USERNAME[0] != '\0') {
    ok = mqtt.connect(DEVICE_ID, MQTT_USERNAME, MQTT_PASSWORD, topicStatus, 1, true, lwtPayload);
  } else {
    ok = mqtt.connect(DEVICE_ID, topicStatus, 1, true, lwtPayload);
  }

  if (ok) {
    mqtt.subscribe(topicCmd, 1);
    char onlinePayload[160];
    String ipStr = WiFi.localIP().toString();
    snprintf(
        onlinePayload, sizeof(onlinePayload),
        "{\"status\":\"online\",\"device\":\"%s\",\"ip\":\"%s\",\"fw\":\"CHILDSAFE_ESP32_HUB_V2\"}",
        DEVICE_ID, ipStr.c_str());
    mqtt.publish(topicStatus, onlinePayload, true);
    Serial.print(F("MQTT:CONNECTED ip="));
    Serial.println(ipStr);
  }
}

void checkAckButton(unsigned long now) {
  int raw = digitalRead(PIN_BTN_ACK);
  if (raw != lastBtnRaw) {
    lastBtnChangeMs = now;
    lastBtnRaw = raw;
  }
  if ((now - lastBtnChangeMs) >= DEBOUNCE_MS && raw != stableBtn) {
    stableBtn = raw;
    if (stableBtn == LOW) {
      dangerMuted = true;
      cautionBeepUntilMs = 0;
      setBuzzer(false);
      ackSeq++;
      // Always notify BOTH USB-Serial and MQTT (host deduplicates ACKs)
      Serial.println(F("ACK"));
      if (mqtt.connected()) {
        char buf[160];
        snprintf(
            buf, sizeof(buf),
            "{\"event\":\"ack\",\"transport\":\"mqtt\",\"state\":\"%c\",\"seq\":%lu,\"uptime_ms\":%lu}",
            currentState, ackSeq, now);
        mqtt.publish(topicAck, buf, false);
      }
    }
  }
}

void updateOutputs(unsigned long now) {
  if ((now - lastHostMs) > WATCHDOG_MS) {
    if (!watchdogTripped) {
      watchdogTripped = true;
      Serial.println(F("WATCHDOG_TIMEOUT"));
      publishTelemetry("watchdog_timeout");
    }
    bool phase = ((now / 500UL) % 2UL) == 0UL;
    setLeds(false, phase, !phase);
    setBuzzer(false);
    return;
  }

  switch (currentState) {
    case 'N':
    case 'G':
      // Never light Green when unobservable; 'G' = mouth tracked under limited scope
      setLeds(true, false, false);
      setBuzzer(false);
      break;
    case 'U': {
      bool blink = ((now / 500UL) % 2UL) == 0UL;
      setLeds(false, blink, false);
      setBuzzer(false);
      break;
    }
    case 'C':
      setLeds(false, true, false);
      setBuzzer(cautionBeepUntilMs > 0 && now < cautionBeepUntilMs);
      break;
    case 'D': {
      bool pulse = ((now / 250UL) % 2UL) == 0UL;
      setLeds(false, false, true);
      setBuzzer(!dangerMuted && pulse);
      break;
    }
    case 'F': {
      bool alt = ((now / 350UL) % 2UL) == 0UL;
      setLeds(false, alt, !alt);
      setBuzzer(false);
      break;
    }
    default:
      setLeds(false, false, false);
      setBuzzer(false);
      break;
  }
}

#if ENABLE_OLED
void updateOled(unsigned long now) {
  if (!oledReady || (now - lastOledMs) < OLED_REFRESH_MS) return;
  lastOledMs = now;
  oled.clearDisplay();
  oled.setTextColor(SSD1306_WHITE);
  oled.setTextSize(1);
  oled.setCursor(0, 0);
  oled.print(F("ChildSafe "));
  oled.print(mqtt.connected() ? F("[MQTT]") : F("[USB]"));

  oled.setTextSize(2);
  oled.setCursor(0, 16);
  if (watchdogTripped) {
    oled.print(F("MAT KET NOI"));
  } else if (currentState == 'D') {
    oled.print(dangerMuted ? F("DA TAT COI") : F("NGUY HIEM!"));
  } else if (currentState == 'C') {
    oled.print(F("CHU Y"));
  } else if (currentState == 'N' || currentState == 'G') {
    oled.print(F("BINH THUONG"));
  } else if (currentState == 'F') {
    oled.print(F("LOI MANG DT"));
  } else {
    oled.print(F("CHUA RO"));
  }

  oled.setTextSize(1);
  oled.setCursor(0, 40);
  if (lastReason[0]) {
    oled.print(lastReason);
  } else if (currentState == 'D') {
    oled.print(F("Bam ACK de tat coi"));
  } else if (currentState == 'G') {
    oled.print(F("Quan sat han che"));
  } else {
    oled.print(F("Giam sat cuc bo"));
  }

  oled.setCursor(0, 54);
  oled.print(F("Src:"));
  oled.print(lastSource);
  oled.print(F(" ACK:"));
  oled.print(ackSeq);
  oled.display();
}
#endif

void setup() {
  pinMode(PIN_LED_GREEN, OUTPUT);
  pinMode(PIN_LED_YELLOW, OUTPUT);
  pinMode(PIN_LED_RED, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_BTN_ACK, INPUT_PULLUP);
  setBuzzer(false);
  setLeds(false, false, false);

  Serial.begin(115200);
  delay(150);

  snprintf(topicCmd, sizeof(topicCmd), "%s/cmd", MQTT_PREFIX);
  snprintf(topicStatus, sizeof(topicStatus), "%s/status", MQTT_PREFIX);
  snprintf(topicAck, sizeof(topicAck), "%s/ack", MQTT_PREFIX);
  snprintf(topicTelemetry, sizeof(topicTelemetry), "%s/telemetry", MQTT_PREFIX);

#if ENABLE_OLED
  Wire.begin(21, 22);
  oledReady = oled.begin(SSD1306_SWITCHCAPVCC, 0x3C);
#endif

  wifiConfigured = (WIFI_SSID[0] != '\0' && strcmp(WIFI_SSID, "TEN_WIFI_NOI_BO") != 0);
  if (wifiConfigured) {
    WiFi.mode(WIFI_STA);
    WiFi.setAutoReconnect(true);
    WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
    mqtt.setServer(MQTT_HOST, MQTT_PORT);
    mqtt.setCallback(onMqttMessage);
    mqtt.setKeepAlive(15);
    mqtt.setSocketTimeout(1); // keep USB-Serial failover non-blocking
    lastWifiAttemptMs = millis();
  }

  lastHostMs = millis();
  runSelfTest();
  Serial.println(F("READY:CHILDSAFE_ESP32_HUB_V2"));
}

void loop() {
  while (Serial.available() > 0) {
    applyCommand((char)Serial.read(), "USB", "");
  }
  unsigned long now = millis();
  maintainNetwork(now);
  checkAckButton(now);
  updateOutputs(now);
#if ENABLE_OLED
  updateOled(now);
#endif
}
