"""Unit & real-TCP loopback integration tests for the Dual-Mode ESP32 Caregiver Hub (Local LAN MQTT + USB-Serial failover)."""
from __future__ import annotations

import json
import socket
import time

import pandas as pd

from childsafe.hardware.arduino_hub import ArduinoHubNotifier, _SimulatedSerial
from childsafe.hardware.mqtt_hub import (
    DualModeCaregiverHub,
    EmbeddedMqttBroker,
    LocalMqttClient,
    MqttCaregiverHub,
    build_connect,
    build_publish,
    build_subscribe,
    create_hardware_hub,
    parse_connect,
    parse_publish,
    topic_matches,
    _read_packet,
    _PKT_CONNACK,
    _PKT_PUBLISH,
    _PKT_SUBACK,
)


def _wait_until(pred, timeout: float = 2.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.015)
    return pred()


def test_mqtt_topic_matcher_and_packet_codec():
    assert topic_matches('childsafe/hub/cmd', 'childsafe/hub/cmd')
    assert topic_matches('childsafe/+/cmd', 'childsafe/hub/cmd')
    assert topic_matches('childsafe/#', 'childsafe/hub/status')
    assert not topic_matches('childsafe/+/cmd', 'childsafe/hub/ack')

    pkt = build_connect(
        'esp32-1',
        keepalive=20,
        username='childsafe',
        password='secret',
        will_topic='childsafe/hub/status',
        will_payload=b'{"status":"offline"}',
        will_qos=1,
        will_retain=True,
    )
    # Strip fixed header + 1-byte remaining length? Parse payload directly via loopback or offset:
    # Remaining length is encoded after byte 0
    idx = 1
    while pkt[idx] & 0x80:
        idx += 1
    parsed = parse_connect(pkt[idx + 1:])
    assert parsed['client_id'] == 'esp32-1'
    assert parsed['username'] == 'childsafe' and parsed['password'] == 'secret'
    assert parsed['will_topic'] == 'childsafe/hub/status'
    assert parsed['will_payload'] == b'{"status":"offline"}'

    pub = build_publish('childsafe/hub/cmd', b'{"state":"D"}', qos=1, retain=False, packet_id=7)
    idx = 1
    while pub[idx] & 0x80:
        idx += 1
    t, data, qos, retain, pid = parse_publish(pub[0] & 0x0F, pub[idx + 1:])
    assert (t, data, qos, retain, pid) == ('childsafe/hub/cmd', b'{"state":"D"}', 1, False, 7)


def test_embedded_broker_auth_and_lwt_delivery():
    broker = EmbeddedMqttBroker('127.0.0.1', 0, username='caregiver', password='lan-only-pass')
    assert broker.start()
    try:
        # Wrong password rejected with CONNACK code 4
        bad = socket.create_connection(('127.0.0.1', broker.port), timeout=2.0)
        try:
            bad.sendall(build_connect('bad-client', username='caregiver', password='wrong'))
            resp = _read_packet(bad)
            assert resp is not None and resp[0] == _PKT_CONNACK and resp[2][1] == 4
        finally:
            bad.close()

        # Observer subscribes to status topic
        seen = []
        obs = LocalMqttClient(
            '127.0.0.1',
            broker.port,
            client_id='observer',
            username='caregiver',
            password='lan-only-pass',
            subscriptions=[('childsafe/hub/status', 1)],
            on_message=lambda topic, payload: seen.append((topic, payload.decode('utf-8'))),
        )
        assert obs.start()
        try:
            time.sleep(0.05)
            # Simulated ESP32 connects with LWT, publishes online, then abruptly drops TCP
            esp = socket.create_connection(('127.0.0.1', broker.port), timeout=2.0)
            esp.sendall(build_connect(
                'esp32-sim',
                keepalive=15,
                username='caregiver',
                password='lan-only-pass',
                will_topic='childsafe/hub/status',
                will_payload=b'{"status":"offline","device":"esp32-sim"}',
                will_qos=1,
                will_retain=True,
            ))
            resp = _read_packet(esp)
            assert resp is not None and resp[0] == _PKT_CONNACK and resp[2][1] == 0
            esp.sendall(build_publish('childsafe/hub/status', b'{"status":"online","device":"esp32-sim"}', qos=0, retain=True))
            assert _wait_until(lambda: any('"online"' in m for _, m in seen))
            # Abrupt drop without DISCONNECT must trigger LWT offline message
            esp.close()
            assert _wait_until(lambda: any('"offline"' in m for _, m in seen))
        finally:
            obs.close()
    finally:
        broker.stop()


def test_mqtt_caregiver_hub_end_to_end_with_simulated_esp32(tmp_path):
    csv_path = tmp_path / 'hardware_delivery.csv'
    acked = []
    hub = MqttCaregiverHub(
        'auto',
        port=0,
        bind_host='127.0.0.1',
        log_path=csv_path,
        heartbeat_s=10.0,
        on_ack=lambda rec: acked.append(rec),
    )
    assert hub.ok and hub.embedded and hub.port > 0
    esp = socket.create_connection(('127.0.0.1', hub.port), timeout=2.0)
    esp.settimeout(1.0)
    try:
        esp.sendall(build_connect(
            'esp32-test',
            keepalive=15,
            will_topic='childsafe/hub/status',
            will_payload=b'{"status":"offline","device":"esp32-test"}',
            will_qos=1,
            will_retain=True,
        ))
        assert _read_packet(esp)[0] == _PKT_CONNACK
        esp.sendall(build_subscribe(1, [('childsafe/hub/cmd', 1)]))
        assert _read_packet(esp)[0] == _PKT_SUBACK
        esp.sendall(build_publish('childsafe/hub/status', b'{"status":"online","device":"esp32-test","ip":"192.168.1.55"}', qos=0, retain=True))
        assert _wait_until(lambda: hub.device_online and hub.device_ip == '192.168.1.55')

        # Never emits 'N' when unobservable; deduplicates identical transitions
        assert hub.update(0, 'unobservable') == 'U'
        assert hub.update(0, 'unobservable') == 'U'
        assert hub.update(2, 'observable', 'knife near mouth') == 'D'

        received_states = []
        for _ in range(2):
            pkt = _read_packet(esp)
            assert pkt is not None and pkt[0] == _PKT_PUBLISH
            topic, payload, _qos, _ret, _pid = parse_publish(pkt[1], pkt[2])
            assert topic == 'childsafe/hub/cmd'
            received_states.append(json.loads(payload.decode('utf-8'))['state'])
        assert received_states == ['U', 'D']

        # Simulated caregiver presses GPIO 33 ACK button on ESP32
        esp.sendall(build_publish('childsafe/hub/ack', b'{"event":"ack","transport":"mqtt","state":"D","seq":1}', qos=0))
        assert _wait_until(lambda: hub.ack_count == 1)
        assert len(acked) == 1 and acked[0]['transport'] == 'mqtt' and acked[0]['state'] == 'D'

        df = pd.read_csv(csv_path)
        assert len(df) == 1 and df.iloc[0]['transport'] == 'mqtt' and int(df.iloc[0]['level']) == 2
    finally:
        esp.close()
        hub.close()


def test_dual_mode_hub_failover_to_serial_and_deduplicated_ack(tmp_path):
    csv_path = tmp_path / 'dual_delivery.csv'
    acked = []
    sim_serial = _SimulatedSerial()

    mqtt_hub = MqttCaregiverHub('auto', port=0, bind_host='127.0.0.1', log_path=csv_path, heartbeat_s=10.0, manage_log=False)
    serial_hub = ArduinoHubNotifier(port='sim', log_path=csv_path, heartbeat_s=10.0, transport=sim_serial, manage_log=False)
    dual = DualModeCaregiverHub(mqtt_hub=mqtt_hub, serial_hub=serial_hub, log_path=csv_path, on_ack=lambda rec: acked.append(rec))

    esp = socket.create_connection(('127.0.0.1', mqtt_hub.port), timeout=2.0)
    esp.settimeout(1.0)
    try:
        # Before ESP32 joins Wi-Fi/MQTT, Dual-Mode routes immediately via USB-Serial!
        assert dual.update(0, 'unobservable') == 'U'
        assert dual.active_transport == 'serial'
        assert sim_serial.sent == ['U']

        # Now ESP32 connects to local LAN MQTT -> Dual-Mode promotes primary transport to MQTT
        esp.sendall(build_connect(
            'esp32-dual',
            keepalive=15,
            will_topic='childsafe/hub/status',
            will_payload=b'{"status":"offline","device":"esp32-dual"}',
            will_qos=1,
            will_retain=True,
        ))
        assert _read_packet(esp)[0] == _PKT_CONNACK
        esp.sendall(build_subscribe(1, [('childsafe/hub/cmd', 1)]))
        assert _read_packet(esp)[0] == _PKT_SUBACK
        esp.sendall(build_publish('childsafe/hub/status', b'{"status":"online","device":"esp32-dual"}', qos=0, retain=True))
        assert _wait_until(lambda: mqtt_hub.device_online)

        assert dual.update(2, 'observable', 'scissors near mouth') == 'D'
        assert dual.active_transport == 'mqtt'

        pkt = _read_packet(esp)
        assert pkt is not None and pkt[0] == _PKT_PUBLISH
        assert json.loads(parse_publish(pkt[1], pkt[2])[1].decode('utf-8'))['state'] == 'D'

        # ESP32 presses ACK button and emits on BOTH MQTT and USB-Serial -> MUST log only ONE deduplicated ACK!
        esp.sendall(build_publish('childsafe/hub/ack', b'{"event":"ack","transport":"mqtt","state":"D"}', qos=0))
        sim_serial.trigger_ack()
        assert _wait_until(lambda: dual.ack_count == 1)
        time.sleep(0.08)
        assert dual.ack_count == 1 and len(acked) == 1

        # Simulate Wi-Fi drop -> broker fires LWT offline -> Dual-Mode automatically fails over to USB-Serial!
        esp.close()
        assert _wait_until(lambda: not mqtt_hub.device_online)
        assert dual.update(1, 'observable', 'fork held in hand') == 'C'
        assert dual.active_transport == 'serial'
        assert dual.failover_count == 1
        assert sim_serial.sent[-1] == 'C'

        # Physical ACK via USB-Serial alone still resolves the alert
        sim_serial.trigger_ack()
        assert _wait_until(lambda: dual.ack_count == 2)
        assert acked[-1]['transport'] == 'serial' and acked[-1]['state'] == 'C'

        df = pd.read_csv(csv_path)
        assert len(df) == 2
        assert list(df['state']) == ['D', 'C']
    finally:
        try:
            esp.close()
        except OSError:
            pass
        dual.close()


def test_create_hardware_hub_factory_modes(tmp_path):
    assert create_hardware_hub() is None

    s_only = create_hardware_hub(arduino_port='sim', log_path=tmp_path / 's.csv')
    try:
        assert isinstance(s_only, ArduinoHubNotifier) and s_only.ok
    finally:
        s_only.close()

    m_only = create_hardware_hub(mqtt_broker='auto', mqtt_port=0, log_path=tmp_path / 'm.csv')
    try:
        assert isinstance(m_only, MqttCaregiverHub) and m_only.ok
    finally:
        m_only.close()

    dual = create_hardware_hub(arduino_port='sim', mqtt_broker='auto', mqtt_port=0, log_path=tmp_path / 'd.csv')
    try:
        assert isinstance(dual, DualModeCaregiverHub) and dual.ok
        st = dual.status()
        assert st['mode'] == 'dual' and st['mqtt']['connected'] and st['serial']['connected']
    finally:
        dual.close()
