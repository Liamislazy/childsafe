"""Live real-world 1- or 2-camera evaluation with blind real-time labeling and optional phone alerts.

    # Two cameras -> laptop -> real parent phone (blind labeling, no video saved)
    python scripts/live_eval_session.py --id dev_khoa_01 --split dev --subject S1 --condition dim_table \\
        --kind adult --consent-confirmed --cam1 0 --cam2 1 --calibration outputs/stereo/B1.json --notify

    # Single camera
    python scripts/live_eval_session.py --id dev_khoa_01 --split dev --subject S1 --condition dim_table \\
        --kind adult --consent-confirmed --cam1 0

Privacy & blind protocol:
  - Never saves video or image frames to disk; writes numbers, timestamps and labels only.
  - In default --blind mode, hides all alert colors, alert text and stereo verdicts from the window so
    the annotator marks ground-truth segments blindly using single keys:
      1 = unsafe_mouthing  (blunt/soft prop near mouth — positive)
      2 = eating_drinking  (real meal / cup / bottle — hard negative)
      3 = overlap_far      (object held 20-40 cm in front of mouth — 2D overlap negative)
      4 = ordinary         (scratch face, rest chin, talk, phone — ordinary negative)
      5 = turned_away      (head turned away from cam 1 — viewpoint recovery check)
      0 / SPACE = stop current label segment
      Q / ESC   = finish session and auto-score
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
from pathlib import Path
import time

import cv2
import numpy as np
import pandas as pd

from childsafe.alerts.temporal import frames_to_events
from childsafe.config import live_checkpoint, load_config
from childsafe.evaluation import two_camera as tc
from childsafe.pipeline import FramePipeline
from childsafe.runtime import configure_runtime
from childsafe.runtime.pairing import PairBuffer
from childsafe.runtime.source import VideoSource
from childsafe.vision.stereo import MouthCheck, StereoCalibration, mouth_object_distance
from childsafe.vision.two_view import check_pair, main_person, point

KEY_LABELS = {
    ord('1'): ('unsafe_mouthing', 'prop_near_mouth'),
    ord('2'): ('eating_drinking', 'meal_or_drink'),
    ord('3'): ('overlap_far', '2d_overlap_far'),
    ord('4'): ('ordinary', 'ordinary_life'),
    ord('5'): ('turned_away', 'head_turned_cam1'),
}
STOP_KEYS = {ord('0'), ord(' ')}

LOG_FIELDS = [
    't', 'clock', 'gap_ms', 'near1', 'level1', 'reason1', 'obs1',
    'level2', 'reason2', 'obs2', 'level_failover', 'level_or', 'b_rescued_unobservable',
    'mode', 'anchor_age_s', 'verdict_both', 'reason_both', 'hull_both_mm', 'veto_both',
    'verdict_anchor', 'reason_anchor', 'hull_anchor_mm', 'veto_anchor',
    'verdict_both_same_label', 'reason_both_same_label', 'verdict_anchor_same_label',
    'reason_anchor_same_label', 'b_mask_stable', 'b_done_ms', 'mouth_reproj_px',
    'outline_gap_mm', 'tip_match_mm', 'd2d_cam1', 'd2d_cam2', 'label1', 'label2',
    'conf1', 'conf2', 'pair_ms',
]
NO_B = dict(verdict='unknown', reason='no camera 2 frame in time', hull_mm=math.nan,
            mouth_reproj_px=math.nan, outline_gap_mm=math.nan)


class BlindLabelTracker:
    """State machine for live blind keyboard interval annotation (seconds from session start)."""

    def __init__(self, min_duration_s: float = 0.05):
        self.min_duration_s = float(min_duration_s)
        self.active: tuple[float, str, str] | None = None
        self.segments: list[dict] = []

    def press(self, key: int, t: float) -> str:
        """Handle a keypress at elapsed time `t`; returns the currently active label (or '')."""
        if key in STOP_KEYS:
            self._close(t)
            return ''
        if key in KEY_LABELS:
            label, activity = KEY_LABELS[key]
            if self.active is not None and self.active[1] == label:
                self._close(t)
                return ''
            self._close(t)
            self.active = (float(t), label, activity)
            return label
        return self.active[1] if self.active is not None else ''

    def finish(self, t: float) -> list[dict]:
        self._close(t)
        return list(self.segments)

    def _close(self, t: float):
        if self.active is None:
            return
        start, label, activity = self.active
        end = max(start, float(t))
        if end - start >= self.min_duration_s:
            self.segments.append(dict(
                start=round(start, 3),
                end=round(end, 3),
                label=label,
                activity=activity,
            ))
        self.active = None

    @property
    def current_label(self) -> str:
        return self.active[1] if self.active is not None else ''

    def to_dataframe(self) -> pd.DataFrame:
        return pd.DataFrame(self.segments, columns=['start', 'end', 'label', 'activity'])


def failover_level(level1: int, obs1: str, level2: int, obs2: str) -> tuple[int, bool]:
    """Dual-View Observability Failover: cam 2 takes over ONLY when cam 1 is unobservable."""
    if obs1 == 'unobservable' and obs2 != 'unobservable':
        return int(level2), True
    return int(level1), False


def poisson_upper_95(events: int, hours: float) -> float:
    """Exact 95% one-sided Poisson upper bound (events/hour) without scipy."""
    if hours <= 0:
        return math.nan
    if events == 0:
        return round(-math.log(0.05) / hours, 2)
    # Wilson-Hilferty chi-square upper quantile for df = 2 * (events + 1), p = 0.95 (z = 1.6448536)
    df = 2.0 * (events + 1)
    z = 1.6448536269514722
    w = 1.0 - 2.0 / (9.0 * df) + z * math.sqrt(2.0 / (9.0 * df))
    upper_count = 0.5 * df * (w ** 3)
    return round(upper_count / hours, 2)


def _about_near_object(reason: str) -> bool:
    text = str(reason or '')
    return any(k in text for k in ('near mouth', 'object at mouth', 'at the mouth')) and 'held in hand' not in text


def _score_stream_levels(t: np.ndarray, levels: np.ndarray, labels: pd.DataFrame, *,
                         min_level: int = 2, tol_s: float = 0.5, merge_s: float = 2.0) -> dict:
    base = levels >= min_level
    danger = labels['label'].isin(tc.POSITIVE) if len(labels) else pd.Series(dtype=bool)
    positives = labels[danger] if len(labels) else pd.DataFrame(columns=['start', 'end'])
    negatives = labels[~danger] if len(labels) else pd.DataFrame(columns=['start', 'end'])
    cuts = sorted({*labels['start'].astype(float), *labels['end'].astype(float)}) if len(labels) else []
    inside = lambda m, rows: any(r.start <= m <= r.end for r in rows.itertuples())
    neg_s = sum(b - a for a, b in zip(cuts, cuts[1:])
                if inside((a + b) / 2, negatives) and not inside((a + b) / 2, positives))
    hits = lambda s, e, rows: any(s <= r.end + tol_s and r.start - tol_s <= e for r in rows.itertuples())
    episodes = frames_to_events(t, base, merge_s) if len(t) else []
    false_alerts = sum(1 for s, e in episodes if not hits(s, e, positives) and hits(s, e, negatives))
    detected = sum(
        bool((base & (t >= r.start - tol_s) & (t <= r.end + tol_s)).any())
        for r in positives.itertuples()
    )
    neg_h = neg_s / 3600.0
    return dict(
        danger_events=int(len(positives)),
        danger_detected=int(detected),
        recall=round(detected / len(positives), 4) if len(positives) else None,
        negative_min=round(neg_s / 60.0, 2),
        false_alerts=int(false_alerts),
        fa_per_hour=round(false_alerts / neg_h, 2) if neg_h > 0 else None,
        fa_per_hour_upper95=poisson_upper_95(false_alerts, neg_h) if neg_h > 0 else None,
    )


def summarize_session(log: pd.DataFrame, labels: pd.DataFrame, delivery: pd.DataFrame | None = None,
                      *, min_level: int = 2, tol_s: float = 0.5) -> dict:
    """Compute real-world summary across Cam 1, Failover, Blind OR, Stereo both/anchor and phone delivery."""
    out: dict = dict(frames=int(len(log)), duration_s=round(float(log['t'].max() - log['t'].min()), 2) if len(log) else 0.0)
    if len(log):
        obs1 = log['obs1'].astype(str)
        obs2 = log['obs2'].astype(str) if 'obs2' in log.columns else pd.Series(['unobservable'] * len(log))
        out['observability'] = dict(
            cam1_observable_pct=round(float((obs1 == 'observable').mean()) * 100, 1),
            cam2_observable_pct=round(float((obs2 == 'observable').mean()) * 100, 1),
            union_observable_pct=round(float(((obs1 == 'observable') | (obs2 == 'observable')).mean()) * 100, 1),
            cam1_unobservable_frames=int((obs1 == 'unobservable').sum()),
            b_rescued_frames=int(log['b_rescued_unobservable'].sum()) if 'b_rescued_unobservable' in log.columns else 0,
        )
        t = log['t'].to_numpy(float)
        out['streams'] = {
            'cam1': _score_stream_levels(t, log['level1'].to_numpy(float), labels, min_level=min_level, tol_s=tol_s),
            'failover': _score_stream_levels(t, log['level_failover'].to_numpy(float), labels, min_level=min_level, tol_s=tol_s),
            'blind_or': _score_stream_levels(t, log['level_or'].to_numpy(float), labels, min_level=min_level, tol_s=tol_s),
        }
        if len(labels):
            _, ev = tc.score_events(log, labels, min_level=min_level, tol_s=tol_s)
            out['stereo_events'] = ev
    if delivery is not None and len(delivery):
        seen = pd.to_numeric(delivery.get('seen_after_s'), errors='coerce').dropna()
        acked = pd.to_numeric(delivery.get('acked_after_s'), errors='coerce').dropna()
        out['phone_delivery'] = dict(
            alerts_sent=int(len(delivery)),
            seen_count=int(len(seen)),
            seen_median_s=round(float(seen.median()), 2) if len(seen) else None,
            acked_count=int(len(acked)),
            acked_median_s=round(float(acked.median()), 2) if len(acked) else None,
        )
    return out


def format_summary_markdown(meta: dict, summary: dict) -> str:
    lines = [
        f"# Phiên đánh giá thực tế: {meta.get('session_id', '')}",
        '',
        f"- Split: `{meta.get('split')}` | Chủ thể: `{meta.get('subject')}` | Điều kiện: `{meta.get('condition')}` | Loại: `{meta.get('kind')}`",
        f"- Chế độ: {'2 camera' if meta.get('two_camera') else '1 camera'} | Gán nhãn mù: `{meta.get('blind')}` | Thời lượng: `{summary.get('duration_s', 0)} s` ({summary.get('frames', 0)} khung)",
        '',
    ]
    obs = summary.get('observability')
    if obs:
        lines += [
            '## Độ phủ quan sát',
            f"- Cam 1 `observable`: **{obs['cam1_observable_pct']}%** | Cam 2: **{obs['cam2_observable_pct']}%** | Hợp nhất 2 cam: **{obs['union_observable_pct']}%**",
            f"- Số khung Cam 1 `unobservable` được Cam 2 cứu: **{obs['b_rescued_frames']} / {obs['cam1_unobservable_frames']}**",
            '',
        ]
    streams = summary.get('streams')
    if streams:
        lines += [
            '## So sánh các chế độ cảnh báo (mức NGUY HIỂM)',
            '| Chế độ | Dương tính bắt được | Recall | Phút âm tính | Báo nhầm | FA/giờ | Cận trên 95% FA/giờ |',
            '|---|---:|---:|---:|---:|---:|---:|',
        ]
        for name, st in streams.items():
            rec = f"{st['recall'] * 100:.1f}%" if st['recall'] is not None else '—'
            fa = f"{st['fa_per_hour']:.2f}" if st['fa_per_hour'] is not None else '—'
            up = f"{st['fa_per_hour_upper95']:.2f}" if st['fa_per_hour_upper95'] is not None else '—'
            lines.append(f"| `{name}` | {st['danger_detected']}/{st['danger_events']} | {rec} | {st['negative_min']} | {st['false_alerts']} | {fa} | {up} |")
        lines.append('')
    ev = summary.get('stereo_events')
    if ev:
        lines += [
            '## Phép kiểm hình học stereo (giả định trên cùng phiên)',
            f"- `both`: sửa {ev['both']['false_fixed']} báo nhầm (mới {ev['both']['false_new']}), mất {ev['both']['danger_lost']} ca nguy hiểm (gần miệng: {ev['both']['near_mouth_danger_lost']})",
            f"- `anchor − both` (tăng thêm): ròng {ev['anchor_delta']['net_extra_false_fixed']} báo nhầm, mất thêm {ev['anchor_delta']['extra_danger_lost']} ca nguy hiểm (cơ hội B mất miệng: {ev['opportunities']})",
            '',
        ]
    phone = summary.get('phone_delivery')
    if phone:
        lines += [
            '## Giao nhận điện thoại thật (`delivery.csv`)',
            f"- Đã gửi: **{phone['alerts_sent']}** | Hiện trên điện thoại: **{phone['seen_count']}** (trung vị `{phone['seen_median_s']} s`) | Người chăm sóc xác nhận: **{phone['acked_count']}** (trung vị `{phone['acked_median_s']} s`)",
            '',
        ]
    return '\n'.join(lines)


def _alert_of(out, row):
    if row is None:
        return 0, ''
    return next(((p['level'], p.get('reason') or '') for p in out['persons'] if p.get('person_id') == row.get('person_id')), (0, ''))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--id', required=True, help='unique session id, e.g. dev_khoa_01')
    ap.add_argument('--split', choices=['dev', 'test'], required=True)
    ap.add_argument('--subject', required=True, help='anonymous subject id, e.g. S1 (keep dev/test disjoint)')
    ap.add_argument('--condition', required=True, help='environment tag, e.g. dim_table, bright_sofa')
    ap.add_argument('--kind', choices=['adult', 'doll'], required=True)
    ap.add_argument('--consent-confirmed', action='store_true')
    ap.add_argument('--cam1', type=int, default=0)
    ap.add_argument('--cam2', type=int, default=None, help='optional second USB camera index')
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--calibration', type=Path, help='optional stereo calibration JSON (when --cam2 is set)')
    ap.add_argument('--near-mm', type=float, default=40.)
    ap.add_argument('--max-gap-ms', type=float, default=50.)
    ap.add_argument('--offset-ms', type=float, default=0.)
    ap.add_argument('--max-age-s', type=float, default=.5)
    ap.add_argument('--head-mm', type=float, default=100.)
    ap.add_argument('--ckpt', type=Path, help='classifier checkpoint (default: live checkpoint)')
    ap.add_argument('--config', type=str)
    ap.add_argument('--head-recovery', action='store_true',
                    help='enable opt-in upper-head CLAHE + roll face recovery (A/B test on dev)')
    ap.add_argument('--upper-body-roi', action='store_true',
                    help='enable opt-in upper-body YOLO ROI fallback when face and hands are missed')
    ap.add_argument('--cusum', action='store_true',
                    help='enable opt-in continuous-time CUSUM + mouth-aperture sequential hazard detector')
    ap.add_argument('--conformal-gate', type=Path, default=None,
                    help='optional calibrated object-level PAC conformal_gate.json')
    ap.add_argument('--show-alerts', action='store_true', help='debug only; disables blind labeling mode')
    ap.add_argument('--notify', action='store_true', help='forward alerts to saved real PhoneNotifier service')
    ap.add_argument('--notify-url', default='')
    ap.add_argument('--notify-token', default='')
    ap.add_argument('--arduino-port', default='', help='optional Arduino/ESP32 Caregiver Hub USB-Serial port (COM3, auto, or sim)')
    ap.add_argument('--mqtt-broker', default='', help="optional Local LAN MQTT broker for ESP32 Hub ('auto' or host[:port])")
    ap.add_argument('--mqtt-port', type=int, default=1883, help='Local LAN MQTT port (default: 1883)')
    ap.add_argument('--mqtt-topic', default='childsafe/hub', help='MQTT topic prefix (default: childsafe/hub)')
    ap.add_argument('--mqtt-username', default='', help='optional MQTT username (password from CHILDSAFE_MQTT_PASSWORD env)')
    ap.add_argument('--out', type=Path, default=Path('outputs/live_eval'))
    args = ap.parse_args()

    if args.kind == 'adult' and not args.consent_confirmed:
        raise SystemExit('an adult session requires written consent: pass --consent-confirmed once signed')
    session_dir = args.out / args.split / args.id
    if session_dir.exists():
        raise SystemExit(f'{session_dir} already exists; pick a new --id so earlier recordings are preserved')
    session_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(args.config)
    cfg['age_group']['enabled'] = False
    if args.head_recovery:
        cfg.setdefault('landmarks', {})['head_recovery'] = True
    if args.upper_body_roi:
        cfg.setdefault('detector', {})['roi_upper_body_fallback'] = True
    if args.cusum:
        cfg.setdefault('rules', {})['cusum_enabled'] = True
    if args.conformal_gate:
        if not args.conformal_gate.is_file():
            raise SystemExit(f'--conformal-gate file not found: {args.conformal_gate}')
        cfg.setdefault('calibration', {})['conformal_gate'] = str(args.conformal_gate.resolve())
    configure_runtime(cfg)
    ckpt = args.ckpt or live_checkpoint()
    two_camera = args.cam2 is not None
    cal = StereoCalibration.load(args.calibration) if (two_camera and args.calibration) else None
    size1 = cal.size1 if cal else (args.width, args.height)
    size2 = cal.size2 if cal else (args.width, args.height)

    first = FramePipeline(cfg, ckpt)
    pipes = [first]
    if two_camera:
        from childsafe.web.two_cameras import for_two_cameras, share_networks
        share_networks(first)
        cfg2 = for_two_cameras(cfg)
        second = FramePipeline(cfg2, None, detector=first.detector, classifier=first.classifier)
        second.provenance = first.provenance
        second.missed_objects = getattr(first, 'missed_objects', None)
        pipes.append(second)

    notifier = None
    if args.notify:
        from childsafe.notify import PhoneNotifier, load_settings
        url, token = (args.notify_url, args.notify_token) if args.notify_url else load_settings()
        if not url or not token:
            raise SystemExit('--notify requires saved phone alert settings or --notify-url and --notify-token')
        notifier = PhoneNotifier(url, token, store=session_dir / 'subscriptions.json')

    hardware_hub = None
    if args.arduino_port or args.mqtt_broker:
        import os as _os
        from childsafe.hardware import create_hardware_hub
        hardware_hub = create_hardware_hub(
            arduino_port=args.arduino_port or None,
            mqtt_broker=args.mqtt_broker or None,
            mqtt_port=args.mqtt_port,
            mqtt_topic=args.mqtt_topic,
            mqtt_username=args.mqtt_username,
            mqtt_password=_os.environ.get('CHILDSAFE_MQTT_PASSWORD', ''),
            log_path=session_dir / 'hardware_delivery.csv',
        )

    sources = [VideoSource(args.cam1, *size1).start()]
    buffer = None
    checker = checker_same = None
    if two_camera:
        sources.append(VideoSource(args.cam2, *size2).start())
        buffer = PairBuffer(args.max_gap_ms / 1000., args.offset_ms / 1000.)
        publish = sources[1].slot.publish
        sources[1].slot.publish = lambda pkt: (buffer.add(pkt), publish(pkt))
        if cal is not None:
            checker = MouthCheck(cal, args.near_mm, max_gap_s=args.max_gap_ms / 1000., max_age_s=args.max_age_s, head_mm=args.head_mm)
            checker_same = MouthCheck(cal, args.near_mm, max_gap_s=args.max_gap_ms / 1000., max_age_s=args.max_age_s, head_mm=args.head_mm)

    tracker = BlindLabelTracker()
    log_rows, feat1_rows, feat2_rows = [], [], []
    blind = not args.show_alerts
    near_ratio = cfg['temporal']['d_enter']
    t0 = time.perf_counter()

    try:
        while True:
            key = cv2.waitKey(1) & 0xFF
            elapsed = time.perf_counter() - t0
            if key in (ord('q'), 27):
                break
            tracker.press(key, elapsed)

            a = sources[0].read()
            if a is None or not a.source_ok or a.frame is None:
                continue
            elapsed = a.received_t - t0
            b, gap = (buffer.match(a) if buffer is not None else (None, math.nan))
            start = time.perf_counter()
            _, _, out1 = pipes[0].process(cv2.cvtColor(a.frame, cv2.COLOR_BGR2RGB), a.received_t)
            feat1_rows.extend(out1['feature_rows'])
            out2 = None
            b_done_ms = math.nan
            if two_camera and b is not None and b.frame is not None:
                _, _, out2 = pipes[1].process(cv2.cvtColor(b.frame, cv2.COLOR_BGR2RGB), b.received_t)
                b_done_ms = round((time.perf_counter() - a.received_t) * 1000, 1)
                feat2_rows.extend(out2['feature_rows'])

            row1 = main_person(out1)
            row2 = None if out2 is None else (main_person(out2) or main_person(out2, need_mouth=False))
            level1, why1 = _alert_of(out1, row1)
            level2, why2 = _alert_of(out2, row2) if out2 is not None else (0, '')
            obs1 = str(out1.get('observation', 'unobservable'))
            obs2 = str(out2.get('observation', 'unobservable')) if out2 is not None else 'unobservable'
            lvl_failover, rescued = failover_level(level1, obs1, level2, obs2)
            lvl_or = max(level1, level2)

            if notifier is not None:
                notifier.frame_seen()
                if lvl_failover >= 2:
                    reason = why2 if rescued else why1
                    notifier.alert(lvl_failover, 'ChildSafe: Cảnh báo nguy hiểm', reason or 'Vật nguy hiểm gần miệng')
            if hardware_hub is not None:
                reason = why2 if rescued else why1
                obs_active = obs2 if rescued else obs1
                hardware_hub.update(lvl_failover, obs_active, reason)

            r = dict(both=NO_B, anchor=NO_B, mode='', anchor_age_s=math.nan)
            r_same = r
            tip_mm = math.nan
            if checker is not None and b is not None and out2 is not None:
                rows = [row1, row2]
                seen = [pipe.geometry_inputs.get(row['person_id'], (None, ())) if row else (None, ())
                        for pipe, row in zip(pipes, rows)]
                person = (a.session_id, b.session_id, (row1 or {}).get('person_id'), (row2 or {}).get('person_id'))
                mouth2 = point(row2, 'mouth')
                r = check_pair(checker, a.received_t, person, rows, seen, gap, mouth2)
                r_same = check_pair(checker_same, a.received_t, person, rows, seen, gap, mouth2, same_label_only=True)
                tip = mouth_object_distance(cal, point(row1, 'mouth'), mouth2, point(row1, 'object_tip'), point(row2, 'object_tip'))
                tip_mm = tip['stereo_d_mm']

            done = time.perf_counter()
            d2d1 = row1.get('d_object', math.nan) if row1 else math.nan
            d2d2 = row2.get('d_object', math.nan) if row2 else math.nan
            veto = {v: int(level1 > 0 and _about_near_object(why1) and r[v]['verdict'] == 'far') for v in ('both', 'anchor')}
            log_rows.append(dict(
                t=round(elapsed, 3), clock=datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3],
                gap_ms=round(gap * 1000, 1) if math.isfinite(gap) else math.nan,
                near1=int(math.isfinite(float(d2d1)) and d2d1 <= near_ratio),
                level1=level1, reason1=why1, obs1=obs1,
                level2=level2, reason2=why2, obs2=obs2,
                level_failover=lvl_failover, level_or=lvl_or, b_rescued_unobservable=int(rescued),
                mode=r['mode'], anchor_age_s=round(r['anchor_age_s'], 3) if math.isfinite(r['anchor_age_s']) else math.nan,
                verdict_both=r['both']['verdict'], reason_both=r['both']['reason'],
                hull_both_mm=r['both']['hull_mm'], veto_both=veto['both'],
                verdict_anchor=r['anchor']['verdict'], reason_anchor=r['anchor']['reason'],
                hull_anchor_mm=r['anchor']['hull_mm'], veto_anchor=veto['anchor'],
                verdict_both_same_label=r_same['both']['verdict'], reason_both_same_label=r_same['both']['reason'],
                verdict_anchor_same_label=r_same['anchor']['verdict'], reason_anchor_same_label=r_same['anchor']['reason'],
                b_mask_stable=int(bool((row2 or {}).get('mask_temporally_stable', False))),
                b_done_ms=b_done_ms, mouth_reproj_px=r['both']['mouth_reproj_px'],
                outline_gap_mm=r['anchor']['outline_gap_mm'], tip_match_mm=tip_mm,
                d2d_cam1=d2d1, d2d_cam2=d2d2,
                label1=(row1 or {}).get('object_label', ''), label2=(row2 or {}).get('object_label', ''),
                conf1=(row1 or {}).get('object_conf', math.nan), conf2=(row2 or {}).get('object_conf', math.nan),
                pair_ms=round((done - start) * 1000, 1),
            ))

            # Blind display: zero alert info leaked to the annotator
            canvas = cv2.resize(a.frame, (640, 360))
            if two_camera and b is not None and b.frame is not None:
                canvas = cv2.hconcat([canvas, cv2.resize(b.frame, (640, 360))])
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 44), (35, 35, 35), -1)
            active = tracker.current_label or 'NONE'
            header = f"{'BLIND' if blind else f'DEBUG L1={level1} L2={level2}'} | t={elapsed:.1f}s | LABEL: {active}"
            cv2.putText(canvas, header, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (240, 240, 240), 2)
            cv2.putText(canvas, '1:unsafe  2:eat/drink  3:overlap_far  4:ordinary  5:turned_away  0/SPACE:stop  Q:quit',
                        (12, canvas.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
            cv2.imshow('ChildSafe Live Evaluation (No Video Saved)', canvas)
    finally:
        final_t = time.perf_counter() - t0
        tracker.finish(final_t)
        for src in sources:
            src.close()
        for pipe in pipes:
            pipe.close()
        if notifier is not None:
            notifier.close()
        if hardware_hub is not None:
            hardware_hub.close()
        cv2.destroyAllWindows()

    labels_df = tracker.to_dataframe()
    log_df = pd.DataFrame(log_rows, columns=LOG_FIELDS)
    labels_df.to_csv(session_dir / 'nhan.csv', index=False, encoding='utf-8-sig')
    log_df.to_csv(session_dir / 'log_su_kien.csv', index=False, encoding='utf-8-sig')
    if feat1_rows:
        pd.DataFrame(feat1_rows).to_csv(session_dir / 'features_cam1.csv', index=False)
    if feat2_rows:
        pd.DataFrame(feat2_rows).to_csv(session_dir / 'features_cam2.csv', index=False)

    delivery_path = session_dir / 'delivery.csv'
    delivery_df = pd.read_csv(delivery_path) if delivery_path.is_file() else None
    meta = dict(
        session_id=args.id, split=args.split, subject=args.subject, condition=args.condition,
        kind=args.kind, consent_confirmed=bool(args.consent_confirmed), blind=blind,
        two_camera=two_camera, calibration=str(args.calibration) if args.calibration else '',
        notify_enabled=bool(args.notify), head_recovery=bool(args.head_recovery),
        upper_body_roi=bool(args.upper_body_roi), cusum_enabled=bool(args.cusum),
        conformal_gate=str(args.conformal_gate) if args.conformal_gate else '',
        recorded_at=datetime.datetime.now().isoformat(timespec='seconds'),
        provenance=first.provenance,
    )
    summary = summarize_session(log_df, labels_df, delivery_df)
    (session_dir / 'session_meta.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    (session_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    md = format_summary_markdown(meta, summary)
    (session_dir / 'summary.md').write_text(md, encoding='utf-8')
    print(md)
    print(f'Saved session outputs (numbers & labels only) to: {session_dir}')


if __name__ == '__main__':
    main()
