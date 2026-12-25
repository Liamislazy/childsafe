"""Optional local hardware companions (e.g., Arduino USB-Serial caregiver alert hub)."""
from childsafe.hardware.arduino_hub import ArduinoHubNotifier, map_state_char

__all__ = ['ArduinoHubNotifier', 'map_state_char']
