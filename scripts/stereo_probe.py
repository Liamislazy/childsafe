"""Live two-camera check: the ChildSafe pipeline on both cameras plus the 3-D mouth-object distance.

    python scripts/stereo_probe.py --calibration outputs/stereo/calibration.json --cam1 0 --cam2 1

Run calibrate_stereo.py first, with the cameras in the same place. The window shows both views,
the mouth centre (green) and the object end nearest the mouth (red) found in each, and:
  2D   the single-camera distance (camera 1), in face widths, as the alert rules use it today
  3D   the triangulated distance in cm, or why it is not trusted (missing point, bad reprojection)
Hold an object at the mouth, then 10/20/30 cm in front of the face, and compare with a ruler.

One person in view. Only numbers are logged (--log, CSV); no image or video is written.
"""
import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import time

import cv2

from childsafe.config import MOBILENET_CHECKPOINT, load_config
from childsafe.pipeline import FramePipeline
from childsafe.vision.stereo import StereoCalibration, mouth_object_distance

FIELDS = ['t', 'stereo_ok', 'stereo_d_mm', 'stereo_d_mm_raw', 'stereo_mouth_reproj_px', 'stereo_tip_reproj_px',
          'stereo_mouth_depth_mm', 'stereo_tip_depth_mm', 'd2d_cam1', 'd2d_cam2', 'label1', 'label2',
          'level1', 'level2', 'frame_gap_ms']


def main_person(out):
    """Feature row of the visible person with the biggest box (the probe expects one person)."""
    rows = [r for r in out['feature_rows'] if r.get('tracked', True) and r.get('mouth_visible')]
    if not rows:
        return None
    return max(rows, key=lambda r: r.get('face_width', 0) or 0)   # nearest face = largest


def point(row, prefix):
    if row is None:
        return (math.nan, math.nan)
    return (float(row.get(prefix + '_x', math.nan)), float(row.get(prefix + '_y', math.nan)))


def level_of(out, row):
    if row is None:
        return 0
    return next((p['level'] for p in out['persons'] if p.get('person_id') == row.get('person_id')), 0)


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
    ap.add_argument('--max-reproj-px', type=float, default=8.,
                    help='untuned starting value; above it the 3-D distance is not trusted')
    ap.add_argument('--log', type=Path, help='CSV of numbers only, e.g. outputs/stereo/probe.csv')
    args = ap.parse_args()
    cal = StereoCalibration.load(args.calibration)
    cfg = load_config()
    cfg['age_group']['enabled'] = False          # an adult acts out the scene
    caps = []
    for index, size in ((args.cam1, cal.size1), (args.cam2, cal.size2)):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0]); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        if not cap.isOpened():
            raise SystemExit(f'camera {index} did not open')
        got = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
        if got != tuple(size):
            raise SystemExit(f'camera {index} gives {got}, calibrated at {tuple(size)}: recalibrate')
        caps.append(cap)
    pipes = [FramePipeline(cfg, args.ckpt), FramePipeline(cfg, args.ckpt)]
    writer, log = None, None
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        log = open(args.log, 'w', newline='', encoding='utf-8')
        writer = csv.DictWriter(log, FIELDS)
        writer.writeheader()
    t0 = time.perf_counter()
    try:
        while True:
            stamps = []
            for cap in caps:
                cap.grab(); stamps.append(time.perf_counter())
            frames = [cap.retrieve()[1] for cap in caps]
            if any(f is None for f in frames):
                continue
            t = stamps[0] - t0
            outs = [pipe.process(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), t)[2] for pipe, f in zip(pipes, frames)]
            rows = [main_person(o) for o in outs]
            r = mouth_object_distance(cal, point(rows[0], 'mouth'), point(rows[1], 'mouth'),
                                      point(rows[0], 'object_tip'), point(rows[1], 'object_tip'),
                                      args.max_reproj_px)
            d2d = [row.get('d_object', math.nan) if row else math.nan for row in rows]
            if r['stereo_ok']:
                text3d = f"3D {r['stereo_d_mm'] / 10:.1f} cm"
            elif not math.isfinite(r['stereo_d_mm_raw']):
                text3d = '3D: mouth or object tip missing in a view'
            else:
                text3d = f"3D rejected: reprojection {max(r['stereo_mouth_reproj_px'], r['stereo_tip_reproj_px']):.0f} px"
            for i, (f, row) in enumerate(zip(frames, rows)):
                lab = (row or {}).get('object_label', '') or '-'
                draw(f, row, f'cam{i + 1} 2D {d2d[i]:.2f} fw  {lab}')
            panel = cv2.hconcat([cv2.resize(f, (640, 360)) for f in frames])
            cv2.putText(panel, text3d, (10, 350), cv2.FONT_HERSHEY_SIMPLEX, 1., (0, 255, 255), 2)
            cv2.imshow('ChildSafe stereo probe (Q to quit)', panel)
            if writer:
                writer.writerow({**{k: r[k] for k in FIELDS if k in r}, 't': round(t, 3),
                                 'd2d_cam1': d2d[0], 'd2d_cam2': d2d[1],
                                 'label1': (rows[0] or {}).get('object_label', ''),
                                 'label2': (rows[1] or {}).get('object_label', ''),
                                 'level1': level_of(outs[0], rows[0]), 'level2': level_of(outs[1], rows[1]),
                                 'frame_gap_ms': round((stamps[1] - stamps[0]) * 1000, 1)})
            if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
                break
    finally:
        for cap in caps:
            cap.release()
        for pipe in pipes:
            pipe.close()
        if log:
            log.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
