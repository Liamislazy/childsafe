"""Optional local hardware companions (Arduino USB-Serial & ESP32 Dual-Mode MQTT + Serial alert hub)."""
from childsafe.hardware.arduino_hub import ArduinoHubNotifier, map_state_char
from childsafe.hardware.mqtt_hub import (
    DualModeCaregiverHub,
    EmbeddedMqttBroker,
    LocalMqttClient,
    MqttCaregiverHub,
    create_hardware_hub,
)

__all__ = [
    'ArduinoHubNotifier',
    'DualModeCaregiverHub',
    'EmbeddedMqttBroker',
    'LocalMqttClient',
    'MqttCaregiverHub',
    'create_hardware_hub',
    'map_state_char',
]
