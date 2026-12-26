/*
 * ChildSafe Local Caregiver Alert Hub (Arduino Uno / Nano / Mega / ESP32)
 *
 * Offline-safe hardware companion for ChildSafe (ViSEF 2026-2027).
 * Plugs into the ChildSafe laptop via USB-Serial (115200 baud, 8N1) and sits at the
 * caregiver's desk/kitchen (away from the child) as a zero-internet backup alert channel.
 *
 * Wiring (Arduino Uno / Nano):
 *   D4  -> 220 ohm -> Green LED  -> GND   (NORMAL & OBSERVABLE)
 *   D5  -> 220 ohm -> Yellow LED -> GND   (CAUTION solid, UNOBSERVABLE slow blink)
 *   D6  -> 220 ohm -> Red LED    -> GND   (DANGER solid/fast blink)
 *   D7  -> Active buzzer (+)     -> GND   (or passive buzzer with tone())
 *   D2  -> Push button           -> GND   (internal INPUT_PULLUP: Physical "ACK / Da xu ly")
 *
 * Serial protocol (115200 baud, single ASCII command chars from laptop):
 *   'N' : Normal & observable (Green ON, buzzer OFF)
 *   'U' : Unobservable / camera occluded (Green OFF, Yellow slow blink, buzzer OFF)
 *   'C' : Caution (Yellow ON, one short beep on entry)
 *   'D' : Danger (Red ON + urgent pulsed buzzer until cleared or ACK pressed)
 *   'F' : Network/Phone Push fault (Red + Yellow alternating blink, short double beep)
 *   'H' : Host heartbeat (resets 10 s watchdog timer, replies "PONG")
 *   'T' : 1-second hardware self-test (cycles LEDs + short beep)
 *
 * Arduino -> Laptop messages (newline terminated):
 *   READY:CHILDSAFE_HUB_V1
 *   ACK
 *   PONG
 *   WATCHDOG_TIMEOUT
 */

#include <Arduino.h>

const uint8_t PIN_LED_GREEN  = 4;
const uint8_t PIN_LED_YELLOW = 5;
const uint8_t PIN_LED_RED    = 6;
const uint8_t PIN_BUZZER     = 7;
const uint8_t PIN_BTN_ACK    = 2;

// Set to true if using a passive piezo buzzer instead of an active 5V buzzer
const bool PASSIVE_BUZZER = false;
const unsigned int BUZZ_FREQ_HZ = 2600;

const unsigned long WATCHDOG_MS = 10000UL;
const unsigned long DEBOUNCE_MS = 50UL;

char currentState = 'U';
bool dangerMuted = false;
bool watchdogTripped = false;
unsigned long lastHostMs = 0;
unsigned long lastBtnChangeMs = 0;
int lastBtnRaw = HIGH;
int stableBtn = HIGH;

void setBuzzer(bool on) {
  if (PASSIVE_BUZZER) {
    if (on) {
      tone(PIN_BUZZER, BUZZ_FREQ_HZ);
    } else {
      noTone(PIN_BUZZER);
    }
  } else {
    digitalWrite(PIN_BUZZER, on ? HIGH : LOW);
  }
}

void setLeds(bool g, bool y, bool r) {
  digitalWrite(PIN_LED_GREEN, g ? HIGH : LOW);
  digitalWrite(PIN_LED_YELLOW, y ? HIGH : LOW);
  digitalWrite(PIN_LED_RED, r ? HIGH : LOW);
}

void runSelfTest() {
  setBuzzer(false);
  setLeds(true, false, false); delay(200);
  setLeds(false, true, false); delay(200);
  setLeds(false, false, true);
  setBuzzer(true); delay(150);
  setBuzzer(false); delay(150);
  setLeds(false, false, false);
  Serial.println(F("SELFTEST:OK"));
}

void handleCommand(char cmd) {
  if (cmd == '\r' || cmd == '\n' || cmd == ' ') return;
  lastHostMs = millis();
  watchdogTripped = false;

  switch (cmd) {
    case 'N':
    case 'G':
    case 'U':
      currentState = cmd;
      dangerMuted = false;
      setBuzzer(false);
      break;
    case 'C':
      if (currentState != 'C' && currentState != 'D') {
        setBuzzer(true);
        delay(80);
        setBuzzer(false);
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
      break;
    case 'H':
      Serial.println(F("PONG"));
      break;
    case 'T':
      runSelfTest();
      break;
    default:
      break;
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
      // Button pressed: mute buzzer immediately and notify laptop
      dangerMuted = true;
      setBuzzer(false);
      Serial.println(F("ACK"));
    }
  }
}

void updateOutputs(unsigned long now) {
  // Watchdog: if host heartbeat stops for >10 s, warn caregiver locally
  if ((now - lastHostMs) > WATCHDOG_MS) {
    if (!watchdogTripped) {
      watchdogTripped = true;
      Serial.println(F("WATCHDOG_TIMEOUT"));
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
      // Unobservable: Green OFF, Yellow slow blink (1 Hz)
      bool blink = ((now / 500UL) % 2UL) == 0UL;
      setLeds(false, blink, false);
      setBuzzer(false);
      break;
    }
    case 'C':
      setLeds(false, true, false);
      setBuzzer(false);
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

void setup() {
  pinMode(PIN_LED_GREEN, OUTPUT);
  pinMode(PIN_LED_YELLOW, OUTPUT);
  pinMode(PIN_LED_RED, OUTPUT);
  pinMode(PIN_BUZZER, OUTPUT);
  pinMode(PIN_BTN_ACK, INPUT_PULLUP);

  Serial.begin(115200);
  lastHostMs = millis();
  runSelfTest();
  Serial.println(F("READY:CHILDSAFE_HUB_V1"));
}

void loop() {
  while (Serial.available() > 0) {
    handleCommand((char)Serial.read());
  }
  unsigned long now = millis();
  checkAckButton(now);
  updateOutputs(now);
}
