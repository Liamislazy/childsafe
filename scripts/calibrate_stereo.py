"""Calibrate two cameras together with a printed checkerboard (live, nothing but corners is kept).

    python scripts/calibrate_stereo.py --cam1 0 --cam2 1 --pattern 9x6 --square-mm 25

Print a checkerboard (9x6 = inner corners across x down), measure one square with a ruler and pass
it as --square-mm: every distance later comes out in that unit. Fix both cameras first; moving
either one afterwards invalidates the calibration.

Hold the board so BOTH cameras see all of it, press SPACE to keep that pose, move/tilt it, repeat
(about 20 poses: near, far, left, right, tilted). Press Q to finish. The last --holdout poses are
not used for fitting; their reprojection error checks the result on poses it has not seen.
No image or video is written; only corner coordinates and the calibration are saved.
"""
import argparse
from datetime import datetime
import json
from pathlib import Path

import cv2
import numpy as np

from childsafe.vision.stereo import board_points, calibrate, find_corners


def holdout_error(cal, corners1, corners2, pattern):
    """Mean reprojection error (px) in camera 2 of board poses estimated from camera 1 alone."""
    errors = []
    obj = board_points(pattern, cal.square_mm)
    for c1, c2 in zip(corners1, corners2):
        ok, rvec, tvec = cv2.solvePnP(obj, c1, cal.K1, cal.D1)
        if not ok:
            continue
        R1, _ = cv2.Rodrigues(rvec)
        R = cal.R @ R1
        T = cal.R @ tvec.reshape(3) + cal.T
        proj, _ = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], T.reshape(3, 1), cal.K2, cal.D2)
        errors.append(float(np.linalg.norm(proj.reshape(-1, 2) - c2.reshape(-1, 2), axis=1).mean()))
    return float(np.mean(errors)) if errors else float('nan')


def open_camera(index, width, height):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise SystemExit(f'camera {index} did not open')
    return cap


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cam1', type=int, default=0)
    ap.add_argument('--cam2', type=int, default=1)
    ap.add_argument('--pattern', default='9x6', help='inner corners, across x down')
    ap.add_argument('--square-mm', type=float, required=True, help='measured side of one square')
    ap.add_argument('--width', type=int, default=1280)
    ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--min-poses', type=int, default=12)
    ap.add_argument('--holdout', type=int, default=4)
    ap.add_argument('--out', type=Path, default=Path('outputs/stereo/calibration.json'))
    args = ap.parse_args()
    pattern = tuple(int(v) for v in args.pattern.lower().split('x'))
    caps = [open_camera(args.cam1, args.width, args.height), open_camera(args.cam2, args.width, args.height)]
    kept1, kept2, sizes = [], [], None
    try:
        while True:
            for cap in caps:
                cap.grab()                       # grab both first so the two frames are close in time
            frames = [cap.retrieve()[1] for cap in caps]
            if any(f is None for f in frames):
                continue
            sizes = [(f.shape[1], f.shape[0]) for f in frames]
            grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
            found = [find_corners(g, pattern) for g in grays]
            views = []
            for f, c in zip(frames, found):
                v = f.copy()
                if c is not None:
                    cv2.drawChessboardCorners(v, pattern, c, True)
                views.append(cv2.resize(v, (640, 360)))
            panel = np.hstack(views)
            both = all(c is not None for c in found)
            msg = f'poses {len(kept1)}  ' + ('SPACE: keep' if both else 'board not seen by both cameras')
            cv2.putText(panel, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 0) if both else (0, 0, 255), 2)
            cv2.imshow('stereo calibration (Q to finish)', panel)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' ') and both:
                kept1.append(found[0]); kept2.append(found[1])
            elif key in (ord('q'), 27):
                break
    finally:
        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()
    if len(kept1) < args.min_poses + args.holdout:
        raise SystemExit(f'kept {len(kept1)} poses; need at least {args.min_poses + args.holdout}')
    fit = slice(0, len(kept1) - args.holdout)
    cal = calibrate(kept1[fit], kept2[fit], pattern, args.square_mm, sizes[0], sizes[1])
    held = holdout_error(cal, kept1[fit.stop:], kept2[fit.stop:], pattern)
    cal.save(args.out)
    meta = dict(created=datetime.now().isoformat(timespec='seconds'), cam1=args.cam1, cam2=args.cam2,
                pattern=list(pattern), square_mm=args.square_mm, poses_fit=fit.stop, poses_holdout=args.holdout,
                rms_px=cal.rms, holdout_mean_reproj_px=held, baseline_mm=cal.baseline_mm)
    args.out.with_suffix('.meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
