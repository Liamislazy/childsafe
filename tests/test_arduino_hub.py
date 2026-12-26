"""Unit tests for the optional Arduino Local Caregiver Alert Hub (no physical hardware needed)."""
import time

import pandas as pd

from childsafe.hardware.arduino_hub import ArduinoHubNotifier, _SimulatedSerial, map_state_char


def test_state_mapping_never_lights_green_when_unobservable():
    assert map_state_char(0, 'observable') == 'N'
    assert map_state_char(0, 'degraded') == 'G'
    assert map_state_char(0, 'unobservable') == 'U'
    assert map_state_char(0, '') == 'U'
    assert map_state_char(0, 'observable', phone_fault=True) == 'F'
    assert map_state_char(0, 'degraded', phone_fault=True) == 'F'
    assert map_state_char(1, 'observable') == 'C'
    assert map_state_char(1, 'unobservable') == 'C'
    assert map_state_char(2, 'observable') == 'D'
    assert map_state_char(2, 'unobservable', phone_fault=True) == 'D'


def test_arduino_hub_sim_sends_deduplicated_states_and_logs_physical_ack(tmp_path):
    sim = _SimulatedSerial()
    acked = []
    csv_path = tmp_path / 'hardware_delivery.csv'
    hub = ArduinoHubNotifier(
        port='sim',
        log_path=csv_path,
        heartbeat_s=10.0,
        on_ack=lambda rec: acked.append(rec),
        transport=sim,
    )
    try:
        # Wait briefly for READY banner
        deadline = time.time() + 1.0
        while not hub.ready and time.time() < deadline:
            time.sleep(0.01)
        assert hub.ok and hub.ready

        # Deduplicated state transitions
        assert hub.update(0, 'unobservable') == 'U'
        assert hub.update(0, 'unobservable') == 'U'
        assert hub.update(0, 'observable') == 'N'
        assert hub.update(2, 'observable', 'knife near mouth') == 'D'
        assert hub.update(2, 'observable', 'knife near mouth') == 'D'
        assert sim.sent == ['U', 'N', 'D']

        # Caregiver presses physical D2 ACK button
        sim.trigger_ack()
        deadline = time.time() + 1.0
        while hub.ack_count == 0 and time.time() < deadline:
            time.sleep(0.01)
        assert hub.ack_count == 1
        assert len(acked) == 1
        assert acked[0]['state'] == 'D' and acked[0]['reason'] == 'knife near mouth'
        assert float(acked[0]['ack_after_s']) >= 0.0

        # Check CSV output
        df = pd.read_csv(csv_path)
        assert len(df) == 1 and df.iloc[0]['state'] == 'D' and int(df.iloc[0]['level']) == 2
    finally:
        hub.close()
    assert not hub.connected
    assert sim.sent[-1] == 'U'  # safe shutdown turns off Green LED


def test_arduino_hub_heartbeat_and_unacked_flush(tmp_path):
    sim = _SimulatedSerial()
    csv_path = tmp_path / 'hardware_delivery.csv'
    hub = ArduinoHubNotifier(port='sim', log_path=csv_path, heartbeat_s=0.08, transport=sim)
    try:
        hub.update(1, 'observable', 'fork held in hand')
        time.sleep(0.18)
        assert 'H' in sim.sent
    finally:
        hub.close()
    df = pd.read_csv(csv_path)
    assert len(df) == 1 and df.iloc[0]['state'] == 'C' and pd.isna(df.iloc[0]['ack_after_s'])


def test_runtime_demo_alert_drives_arduino_hub(tmp_path):
    from childsafe.config import load_config
    from childsafe.web.app import RuntimeDemo

    sim = _SimulatedSerial()
    hub = ArduinoHubNotifier(port='sim', log_path=tmp_path / 'hw.csv', heartbeat_s=10.0, transport=sim)
    demo = RuntimeDemo.__new__(RuntimeDemo)
    demo.cfg = load_config()
    demo.notifier = None
    demo.hardware_hub = hub
    try:
        demo._alert(dict(level=0, observation='unobservable', reason=''), 0.1)
        demo._alert(dict(level=0, observation='observable', reason=''), 0.2)
        demo._alert(dict(level=2, observation='observable', reason='knife near mouth'), 0.3)
        assert sim.sent == ['U', 'N', 'D']
    finally:
        hub.close()

