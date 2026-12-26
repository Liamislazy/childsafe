"""Local multi-person live-camera alert runtime.

    python scripts/web_demo.py
    python scripts/web_demo.py --model standard=path/to/best.pt --model robust=path/to/best.pt

The first existing checkpoint drives live alerts (only that one is loaded). Open http://127.0.0.1:8000 and
click "Start camera". Localhost only; frames are never saved. Numeric session
features remain in memory until reset and can be downloaded explicitly.
"""
import argparse
import os
import sys
from pathlib import Path

# The shared .venv has the main checkout installed; this copy must serve its own code.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

import uvicorn

from childsafe.config import (EVERYDAY_CHECKPOINTS, ROOT, FULL_DATASET_CHECKPOINT, MOBILENET_CHECKPOINT, live_checkpoint,
                               load_config)
from childsafe.notify import PhoneNotifier, load_settings, save_settings
from childsafe.web.app import RuntimeDemo, create_app
from childsafe.runtime import configure_runtime
from childsafe.runtime.resources import processor_speed

RUNS = ROOT / "outputs" / "kaggle_v3" / "childsafe" / "outputs" / "runs"
# The FIRST existing checkpoint drives live alerts: a network that also learned from everyday photos
# (scripts/train_everyday.py; it knows pens, coins, food and "other"), the large one on machines with a strong NVIDIA
# card. "MobileNetV3-Large" knows only the ten ChildSUn classes, so it forces unfamiliar objects into one of them.
DEFAULT = {"ConvNeXt-Small (everyday photos)": EVERYDAY_CHECKPOINTS["gpu"],
           "MobileNetV3-Large (everyday photos)": EVERYDAY_CHECKPOINTS["any"],
           "MobileNetV3-Large": MOBILENET_CHECKPOINT,
           "full dataset (Kaggle)": FULL_DATASET_CHECKPOINT,
           "robust + other (Open Images)": ROOT / "outputs" / "with_other" / "runs" / "efficientnet_b0_group_robust" / "best.pt",
           "standard": RUNS / "efficientnet_b0_group" / "best.pt",
           "robust (A5)": RUNS / "efficientnet_b0_group_robust" / "best.pt"}
# Not shown by default; add with --model "robust + other (102 OI classes)=outputs/with_other_train/runs/efficientnet_b0_group_robust/best.pt"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[], help="name=path/to/best.pt (repeatable)")
    ap.add_argument("--config", default=None)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument('--cpu-threads', type=int, help='batch-one CPU thread budget; 0 restores library defaults')
    ap.add_argument('--object-model', help='local trained object-only .pt; keeps the primary person model')
    ap.add_argument("--accurate", action="store_true",
                    help="GPU: keep the larger yolo11m-seg detector even if this card is slow")
    ap.add_argument("--fast", action="store_true", help="GPU: use the smaller networks (yolo11s-seg, MobileNetV3): faster, but they miss more")
    ap.add_argument("--single-person", action="store_true",
                    help="follow only the largest person (ignore photos/screens/small faces in view)")
    ap.add_argument("--max-people", type=int,
                    help="most people tracked at once (1-10; default from config: 6). More people cost more time per frame")
    ap.add_argument("--no-age-filter", action="store_true",
                    help="alert for everyone, adults included (demos and tests where an adult acts out a child)")
    ap.add_argument("--two-cam-policy", choices=["or", "failover", "stereo_failover"], default=None,
                    help="two-camera fusion policy: 'or' (default), 'failover', or 'stereo_failover' (failover + 3-D stereo veto)")
    ap.add_argument("--cusum", action="store_true",
                    help="opt-in continuous-time CUSUM + mouth-aperture sequential hazard detector")
    ap.add_argument("--conformal-gate", default=None,
                    help="opt-in path to calibrated object-level PAC conformal_gate.json")
    ap.add_argument("--head-recovery", action="store_true",
                    help="opt-in upper-head CLAHE + roll face recovery for high-angle / dim-light scenes")
    ap.add_argument("--upper-body-roi", action="store_true",
                    help="opt-in upper-body YOLO zoom fallback when both face and hands are missed")
    ap.add_argument("--notify-url", default=os.environ.get("CHILDSAFE_NOTIFY_URL", ""),
                    help="phone-alert service URL (docs/phone_alerts.md); token from CHILDSAFE_NOTIFY_TOKEN. "
                         "Without it, the URL and token saved by --remember-phone are used")
    ap.add_argument("--remember-phone", action="store_true",
                    help="save --notify-url and CHILDSAFE_NOTIFY_TOKEN on this machine (git-ignored outputs/) "
                         "so later runs send phone alerts with no flag or variable")
    ap.add_argument("--no-phone", action="store_true", help="do not send phone alerts this run")
    ap.add_argument("--phone-sim", action="store_true",
                    help="send the alerts to a simulated phone in the browser (http://127.0.0.1:8010/sim) "
                         "instead of real phones; needs no Render and no internet")
    ap.add_argument("--arduino-port", default=None,
                    help="optional Arduino/ESP32 Caregiver Hub USB-Serial port (e.g. COM3, auto, or sim; docs/arduino_caregiver_hub.md)")
    ap.add_argument("--mqtt-broker", default=None,
                    help="optional Local LAN MQTT broker for ESP32 Caregiver Hub ('auto' for built-in LAN broker, or host[:port]; docs/esp32_mqtt_caregiver_hub.md)")
    ap.add_argument("--mqtt-port", type=int, default=None,
                    help="Local LAN MQTT broker port (default: 1883)")
    ap.add_argument("--mqtt-topic", default=None,
                    help="MQTT topic prefix for ESP32 hub (default: childsafe/hub)")
    ap.add_argument("--mqtt-username", default=None,
                    help="optional MQTT username (password read from CHILDSAFE_MQTT_PASSWORD env var)")
    args = ap.parse_args()
    models = dict(m.split("=", 1) for m in args.model) if args.model else {k: str(v) for k, v in DEFAULT.items() if v.exists()}
    if not args.model and live_checkpoint(args.fast) != EVERYDAY_CHECKPOINTS["gpu"]:
        models.pop("ConvNeXt-Small (everyday photos)", None)
    if not models:
        raise SystemExit(f"No local checkpoint found. Expected {MOBILENET_CHECKPOINT} or pass --model name=path/to/best.pt")
    for name, p in models.items():
        if not Path(p).exists():
            raise SystemExit(f"checkpoint for '{name}' not found: {p}")
    cfg = load_config(args.config)
    if args.cpu_threads is not None:
        cfg['runtime']['cpu_threads'] = args.cpu_threads
    if args.object_model:
        if not Path(args.object_model).is_file():
            raise SystemExit('Supplemental object checkpoint does not exist; train/download it explicitly first.')
        cfg['detector']['supplemental_weights'] = str(Path(args.object_model).resolve())
    configure_runtime(cfg)
    if args.single_person:
        cfg['runtime']['primary_person_only'] = True
    if args.no_age_filter:
        cfg.setdefault('age_group', {})['enabled'] = False
    if args.two_cam_policy is not None:
        cfg.setdefault('runtime', {})['two_camera_policy'] = args.two_cam_policy
    if args.cusum:
        cfg.setdefault('rules', {})['cusum_enabled'] = True
    if args.conformal_gate:
        if not Path(args.conformal_gate).is_file():
            raise SystemExit(f'--conformal-gate file not found: {args.conformal_gate}')
        cfg.setdefault('calibration', {})['conformal_gate'] = str(Path(args.conformal_gate).resolve())
    if args.head_recovery:
        cfg.setdefault('landmarks', {})['head_recovery'] = True
    if args.upper_body_roi:
        cfg.setdefault('detector', {})['roi_upper_body_fallback'] = True
    if args.max_people is not None:
        if not 1 <= args.max_people <= 10:
            raise SystemExit('--max-people must be between 1 and 10')
        cfg['runtime']['max_people'] = args.max_people
    if args.accurate:
        cfg['detector']['gpu_max_ms'] = None
    if args.fast:
        cfg['detector']['weights_gpu'] = cfg['detector']['weights_gpu_fast']
    if args.phone_sim:
        if args.notify_url or args.remember_phone or args.no_phone:
            raise SystemExit("--phone-sim replaces the real phones: leave out --notify-url, --remember-phone and --no-phone")
        from childsafe.web.phone_sim import STATE, start_in_background
        sim = start_in_background(8010)          # before the models load, so a busy port shows at once
    demo = RuntimeDemo(cfg, models)
    if args.phone_sim:
        demo.notifier = PhoneNotifier(*sim, store=STATE / 'subscriptions.json')
        print(f"simulated phone: {sim[0]}/sim (no real phone gets alerts this run)")
    url, token = args.notify_url, os.environ.get("CHILDSAFE_NOTIFY_TOKEN", "")
    if url and not token:
        raise SystemExit("Set CHILDSAFE_NOTIFY_TOKEN to the service's ALERT_TOKEN (docs/phone_alerts.md).")
    if args.remember_phone:
        if not url:
            raise SystemExit("--remember-phone needs --notify-url and CHILDSAFE_NOTIFY_TOKEN once.")
        save_settings(url, token)
        print("phone alert settings saved on this machine; next time just run the demo")
    if not url and not args.phone_sim:
        url, token = load_settings()      # saved earlier with --remember-phone
    if url and not args.no_phone:
        demo.notifier = PhoneNotifier(url, token)
        print(f"phone alerts: {url}")
    pa_cfg = cfg.get('phone_alerts', {})
    arduino_port = args.arduino_port or pa_cfg.get('arduino_port')
    mqtt_broker = args.mqtt_broker or pa_cfg.get('mqtt_broker')
    if arduino_port or mqtt_broker:
        from childsafe.hardware import create_hardware_hub
        demo.hardware_hub = create_hardware_hub(
            arduino_port=arduino_port,
            mqtt_broker=mqtt_broker,
            mqtt_port=args.mqtt_port or int(pa_cfg.get('mqtt_port', 1883)),
            mqtt_topic=args.mqtt_topic or str(pa_cfg.get('mqtt_topic_prefix', 'childsafe/hub')),
            mqtt_username=args.mqtt_username or str(pa_cfg.get('mqtt_username') or ''),
            mqtt_password=os.environ.get('CHILDSAFE_MQTT_PASSWORD', ''),
        )
        if demo.hardware_hub is not None:
            st = demo.hardware_hub.status()
            if demo.hardware_hub.ok:
                print(f"hardware caregiver hub ready: {st}")
            else:
                print(f"WARNING: hardware caregiver hub unavailable ({demo.hardware_hub.error})")
    speed = processor_speed()
    if speed is not None and speed < 90:
        print(f"WARNING: this computer holds its processor at {speed:.0f}% of its rated speed, so every frame is slower. "
              "Plug in the original charger and choose a faster fan mode (ASUS: MyASUS or Fn+F).")
    print(f"open http://127.0.0.1:{args.port}")
    try:
        uvicorn.run(create_app(demo), host="127.0.0.1", port=args.port, log_level="warning")
    finally:
        demo.close()


if __name__ == "__main__":
    main()
