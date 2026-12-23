"""Live two-camera check: can camera 2 prove that camera 1's "near the mouth" is only an overlap?

    python scripts/stereo_probe.py --calibration outputs/stereo/calibration.json --cam1 0 --cam2 1
    ... --trials 24 --log outputs/25/log_cap.csv      near/far trials (plan: score_two_cameras.py)
    ... --log outputs/26/log_su_kien.csv              one uninterrupted session

Run calibrate_stereo.py first, with the cameras in the same place. Two versions run side by side:
  both     decides only while both cameras see the mouth
  anchor   also when camera 2 loses the mouth, from camera 1's direction and the last 3-D position
Each says far / possible / unknown (with the reason). `veto` = far while camera 1's alert is about an
object near the mouth; alerts for a knife or scissors held in the hand are never vetoed. This only
logs a hypothetical decision: it never changes an alert.

Keys: Q quit. H hide camera 2's mouth in software (logged, so it is never mixed with real losses).
With --trials: SPACE starts the next trial, R repeats the last one (both attempts stay in the log).
One person in view. Only numbers are logged; no image or video is written.
"""
import argparse
import csv
import datetime
import math
from pathlib import Path
import time

import cv2

from childsafe.config import MOBILENET_CHECKPOINT, load_config
from childsafe.pipeline import FramePipeline
from childsafe.runtime.pairing import PairBuffer
from childsafe.runtime.source import VideoSource
from childsafe.vision.stereo import MouthCheck, StereoCalibration, hand_region, mouth_object_distance

FIELDS = ['t', 'clock', 'trial', 'attempt', 'hidden_b', 'gap_ms', 'near1', 'level1', 'reason1', 'mode', 'anchor_age_s',
          'verdict_both', 'reason_both', 'hull_both_mm', 'veto_both', 'verdict_anchor', 'reason_anchor', 'hull_anchor_mm',
          'veto_anchor', 'mouth_reproj_px', 'outline_gap_mm', 'tip_match_mm', 'd2d_cam1', 'd2d_cam2', 'label1', 'label2',
          'conf1', 'conf2', 'check_ms', 'pair_ms']
NO_B = dict(verdict='unknown', reason='no camera 2 frame in time', hull_mm=math.nan, mouth_reproj_px=math.nan,
            outline_gap_mm=math.nan)


def about_near_object(reason):
    """Is this alert about an object near the mouth (and not about something held, or no object at all)?"""
    return any(k in (reason or '') for k in ('near mouth', 'object at mouth', 'at the mouth')) and 'held in hand' not in reason


def main_person(out, need_mouth=True):
    """Feature row of the person with the biggest face (the probe expects one person)."""
    rows = [r for r in out['feature_rows'] if r.get('tracked', True) and (r.get('mouth_visible') or not need_mouth)]
    if not rows:
        return None
    return max(rows, key=lambda r: r.get('face_width', 0) or 0)   # nearest face = largest


def point(row, prefix):
    if row is None:
        return (math.nan, math.nan)
    return (float(row.get(prefix + '_x', math.nan)), float(row.get(prefix + '_y', math.nan)))


def occlusion_region(row, hands, size):
    region = hand_region(hands, size)
    # The face ROI comes from face landmarks in original image coordinates. It can be
    # present even when the mouth is rejected because the head is turned.
    if row and row.get('face_ok'):
        bounds = [row.get(f'quality_roi_{key}', math.nan) for key in ('x0', 'y0', 'x1', 'y1')]
        if all(math.isfinite(value) for value in bounds):
            x0, y0, x1, y1 = map(int, bounds)
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(size[0], x1), min(size[1], y1)
            if x0 < x1 and y0 < y1:
                region[y0:y1, x0:x1] = True
    return region


def check_pair(checker, t, person, rows, seen, gap, mouth2):
    """Prepare the same conservative evidence for both stereo verdicts."""
    labels = [(row or {}).get('object_label') or '' for row in rows]
    single_object_per_view = all(
        row and row.get('scene_objects') == 1 and row.get('assigned_objects') == 1
        and not row.get('association_ambiguous')
        for row in rows
    )
    return checker.update(
        t, person, point(rows[0], 'mouth'), mouth2, seen[0][0], seen[1][0], gap,
        hidden1=occlusion_region(rows[0], seen[0][1], checker.cal.size1),
        hidden2=occlusion_region(rows[1], seen[1][1], checker.cal.size2),
        score_ok=all(row and row.get('mask_reliable') and row.get('frame_valid', True) for row in rows),
        same_name=bool(labels[0]) and labels[0] == labels[1],
        single_object_per_view=single_object_per_view,
    )


def alert_of(out, row):
    if row is None:
        return 0, ''
    return next(((p['level'], p.get('reason') or '') for p in out['persons'] if p.get('person_id') == row.get('person_id')), (0, ''))


def draw(frame, row, label):
    for prefix, colour in (('mouth', (0, 200, 0)), ('object_tip', (0, 0, 255))):
        x, y = point(row, prefix)
        if math.isfinite(x):
            cv2.circle(frame, (int(x), int(y)), 7, colour, 2)
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .9, (255, 255, 255), 2)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--calibration', type=Path, required=True)
    ap.add_argument('--cam1', type=int, default=0)
    ap.add_argument('--cam2', type=int, default=1)
    ap.add_argument('--ckpt', type=Path, default=MOBILENET_CHECKPOINT)
    ap.add_argument('--near-mm', type=float, default=40., help='what counts as at the mouth (untuned)')
    ap.add_argument('--max-gap-ms', type=float, default=50., help='pairing limit (untuned)')
    ap.add_argument('--offset-ms', type=float, default=0., help='offset_ms from measure_two_cameras.py')
    ap.add_argument('--max-age-s', type=float, default=.5, help='oldest usable 3-D mouth position (untuned)')
    ap.add_argument('--head-mm', type=float, default=100.,
                    help='when camera 2 lost the mouth: object this close to it may be hidden by the head (untuned)')
    ap.add_argument('--trials', type=int, default=0, help='number of trials to record; 0 = one continuous log')
    ap.add_argument('--trial-seconds', type=float, default=3.)
    ap.add_argument('--log', type=Path, help='CSV of numbers only, e.g. outputs/stereo/probe.csv')
    args = ap.parse_args()
    if args.trials and not args.log:
        raise SystemExit('--trials needs --log')
    cal = StereoCalibration.load(args.calibration)
    cfg = load_config()
    cfg['age_group']['enabled'] = False          # an adult acts out the scene
    pipes = [FramePipeline(cfg, args.ckpt), FramePipeline(cfg, args.ckpt)]
    sources = [VideoSource(args.cam1, *cal.size1).start(), VideoSource(args.cam2, *cal.size2).start()]
    buffer = PairBuffer(args.max_gap_ms / 1000, args.offset_ms / 1000)
    publish = sources[1].slot.publish                 # camera 2: keep a few recent frames to choose from
    sources[1].slot.publish = lambda packet: (buffer.add(packet), publish(packet))
    checker = MouthCheck(cal, args.near_mm, max_gap_s=args.max_gap_ms / 1000, max_age_s=args.max_age_s, head_mm=args.head_mm)
    writer, log = None, None
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        log = open(args.log, 'x', newline='', encoding='utf-8')
        writer = csv.DictWriter(log, FIELDS)
        writer.writeheader()
    near_ratio = cfg['temporal']['d_enter']
    trial, attempt, until, hide = 0, 0, -math.inf, False
    t0 = time.perf_counter()
    try:
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord('h'):
                hide = not hide
            a = sources[0].read()
            if a is None or not a.source_ok or a.frame is None:
                continue
            recording = a.received_t < until
            if args.trials and not recording:
                if key == ord(' ') and trial < args.trials:
                    trial, attempt, until, recording = trial + 1, 1, a.received_t + args.trial_seconds, True
                elif key == ord('r') and trial:
                    attempt, until, recording = attempt + 1, a.received_t + args.trial_seconds, True
            b, gap = buffer.match(a)
            start = time.perf_counter()
            packets = [a] if b is None else [a, b]
            for i, (p, size) in enumerate(zip(packets, (cal.size1, cal.size2))):
                if (p.frame.shape[1], p.frame.shape[0]) != tuple(size):
                    raise SystemExit(f'camera {i + 1} gives {p.frame.shape[1]}x{p.frame.shape[0]}, calibrated at {size}: recalibrate')
            frames = [p.frame.copy() for p in packets]
            outs = [pipe.process(cv2.cvtColor(p.frame, cv2.COLOR_BGR2RGB), p.received_t)[2] for pipe, p in zip(pipes, packets)]
            row1 = main_person(outs[0])
            row2 = None if b is None else main_person(outs[1]) or main_person(outs[1], need_mouth=False)
            rows = [row1, row2]
            labels = [(row or {}).get('object_label') or '' for row in rows]
            mouth2 = (math.nan, math.nan) if hide else point(row2, 'mouth')
            check = time.perf_counter()
            if b is None:
                r = dict(both=NO_B, anchor=NO_B, mode='', anchor_age_s=math.nan)
            else:
                seen = [pipe.geometry_inputs.get(row['person_id'], (None, ())) if row else (None, ()) for pipe, row in zip(pipes, rows)]
                person = (a.session_id, b.session_id, (row1 or {}).get('person_id'), (row2 or {}).get('person_id'))
                r = check_pair(checker, a.received_t, person, rows, seen, gap, mouth2)
            done = time.perf_counter()
            level, why = alert_of(outs[0], row1)
            veto = {v: int(level > 0 and about_near_object(why) and r[v]['verdict'] == 'far') for v in ('both', 'anchor')}
            tip = mouth_object_distance(cal, point(row1, 'mouth'), mouth2, point(row1, 'object_tip'), point(row2, 'object_tip'))
            d2d = [row.get('d_object', math.nan) if row else math.nan for row in rows]
            shown = r['anchor']
            text = f"{shown['verdict']} ({r['mode'] or '-'}): " + (shown['reason'] or (
                f"at least {shown['hull_mm'] / 10:.0f} cm" if math.isfinite(shown['hull_mm']) else 'nothing near the mouth'))
            for i, (f, row) in enumerate(zip(frames, rows)):
                draw(f, row, f'cam{i + 1} 2D {d2d[i]:.2f} fw  {labels[i] or "-"}')
            panel = cv2.hconcat([cv2.resize(f, (640, 360)) for f in (frames * 2)[:2]])
            cv2.putText(panel, text, (10, 350), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 255, 255), 2)
            status = f't {a.received_t - t0:.1f}' + ('  B MOUTH HIDDEN' if hide else '') + (
                f'  trial {trial}/{args.trials} ' + ('REC' if recording else 'SPACE next, R repeat') if args.trials else '')
            cv2.putText(panel, status, (10, 320), cv2.FONT_HERSHEY_SIMPLEX, .7, (0, 0, 255) if recording else (255, 255, 255), 2)
            cv2.imshow('ChildSafe stereo probe (Q to quit)', panel)
            if writer and (recording or not args.trials):
                writer.writerow(dict(
                    t=round(a.received_t - t0, 3), clock=datetime.datetime.now().strftime('%H:%M:%S.%f')[:-3],
                    trial=trial if recording else '', attempt=attempt if recording else '', hidden_b=int(hide),
                    gap_ms=round(gap * 1000, 1), near1=int(math.isfinite(float(d2d[0])) and d2d[0] <= near_ratio), level1=level, reason1=why,
                    mode=r['mode'], anchor_age_s=round(r['anchor_age_s'], 3),
                    **{f'{k}_{v}': r[v][k] for v in ('both', 'anchor') for k in ('verdict', 'reason')},
                    hull_both_mm=r['both']['hull_mm'], hull_anchor_mm=r['anchor']['hull_mm'],
                    veto_both=veto['both'], veto_anchor=veto['anchor'],
                    mouth_reproj_px=r['both']['mouth_reproj_px'], outline_gap_mm=r['anchor']['outline_gap_mm'],
                    tip_match_mm=tip['stereo_d_mm'], d2d_cam1=d2d[0], d2d_cam2=d2d[1], label1=labels[0], label2=labels[1],
                    conf1=(row1 or {}).get('object_conf'), conf2=(row2 or {}).get('object_conf'),
                    check_ms=round((done - check) * 1000, 1), pair_ms=round((done - start) * 1000, 1)))
    finally:
        for source in sources:
            source.close()
        for pipe in pipes:
            pipe.close()
        if log:
            log.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
