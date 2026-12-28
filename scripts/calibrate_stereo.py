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

from childsafe.runtime.source import VideoSource
from childsafe.vision.stereo import align_corners, board_points, calibrate, find_corners


def pose_errors(cal, corners1, corners2, pattern):
    """Per-pose mean reprojection error (px) in camera 2 of board poses estimated from camera 1 alone."""
    errors = []
    obj = board_points(pattern, cal.square_mm)
    for c1, c2 in zip(corners1, corners2):
        c1, c2 = align_corners(c1, c2)
        ok, rvec, tvec = cv2.solvePnP(obj, c1, cal.K1, cal.D1)
        if not ok:
            errors.append(float('nan'))
            continue
        R1, _ = cv2.Rodrigues(rvec)
        R = cal.R @ R1
        T = cal.R @ tvec.reshape(3) + cal.T
        proj, _ = cv2.projectPoints(obj, cv2.Rodrigues(R)[0], T.reshape(3, 1), cal.K2, cal.D2)
        errors.append(float(np.linalg.norm(proj.reshape(-1, 2) - c2.reshape(-1, 2), axis=1).mean()))
    return errors


def holdout_error(cal, corners1, corners2, pattern):
    """Mean reprojection error (px) in camera 2 of board poses estimated from camera 1 alone."""
    errors = [e for e in pose_errors(cal, corners1, corners2, pattern) if np.isfinite(e)]
    return float(np.mean(errors)) if errors else float('nan')


def open_camera(index, width, height, fps=30):
    cap = cv2.VideoCapture(
        index,
        cv2.CAP_DSHOW,
        [
            cv2.CAP_PROP_FOURCC,
            cv2.VideoWriter_fourcc(*'MJPG'),
            cv2.CAP_PROP_FRAME_WIDTH,
            width,
            cv2.CAP_PROP_FRAME_HEIGHT,
            height,
            cv2.CAP_PROP_FPS,
            int(fps),
        ],
    )
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, int(fps))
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
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--min-poses', type=int, default=12)
    ap.add_argument('--holdout', type=int, default=4)
    ap.add_argument('--out', type=Path, default=Path('outputs/stereo/calibration.json'))
    args = ap.parse_args()
    pattern = tuple(int(v) for v in args.pattern.lower().split('x'))
    sources = [
        VideoSource(args.cam1, args.width, args.height, fps=args.fps).start(),
        VideoSource(args.cam2, args.width, args.height, fps=args.fps).start(),
    ]
    kept1, kept2, sizes = [], [], None
    latest = [None, None]
    prev_corners = [None, None]
    try:
        while True:
            for i, src in enumerate(sources):
                pkt = src.read(timeout=0.1)
                if pkt is not None and pkt.source_ok and pkt.frame is not None:
                    latest[i] = pkt
            if any(p is None for p in latest):
                if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
                    break
                continue
            frames = [p.frame for p in latest]
            dt_ms = abs(latest[0].received_t - latest[1].received_t) * 1000.0
            sizes = [(f.shape[1], f.shape[0]) for f in frames]
            grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
            found = [find_corners(g, pattern) for g in grays]
            both = all(c is not None for c in found)
            if both:
                found[0], found[1] = align_corners(found[0], found[1])
            move_px = float('inf')
            if both and all(p is not None for p in prev_corners):
                m1 = float(np.linalg.norm(found[0].reshape(-1, 2) - prev_corners[0].reshape(-1, 2), axis=1).mean())
                m2 = float(np.linalg.norm(found[1].reshape(-1, 2) - prev_corners[1].reshape(-1, 2), axis=1).mean())
                move_px = max(m1, m2)
            prev_corners = [c.copy() if c is not None else None for c in found]
            views = []
            for f, c in zip(frames, found):
                v = f.copy()
                if c is not None:
                    cv2.drawChessboardCorners(v, pattern, c, True)
                views.append(cv2.resize(v, (640, 360)))
            panel = np.hstack(views)
            still = both and move_px <= 1.5 and dt_ms <= 80.0
            if not both:
                msg, color = f'poses {len(kept1)}  board not seen by both cameras', (0, 0, 255)
            elif still:
                msg, color = f'poses {len(kept1)}  STILL ({move_px:.1f}px, dt={dt_ms:.0f}ms) SPACE: keep', (0, 255, 0)
            else:
                mv = f'{move_px:.1f}px' if np.isfinite(move_px) else 'new'
                msg, color = f'poses {len(kept1)}  HOLD STILL ({mv}, dt={dt_ms:.0f}ms)...', (0, 255, 255)
            cv2.putText(panel, msg, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .75, color, 2)
            cv2.imshow('stereo calibration (Q to finish)', panel)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' ') and both:
                kept1.append(found[0]); kept2.append(found[1])
                print(f'kept pose {len(kept1)} (move={move_px:.2f}px, dt={dt_ms:.1f}ms)', flush=True)
            elif key in (ord('q'), 27):
                break
    finally:
        for src in sources:
            src.close()
        cv2.destroyAllWindows()
    if len(kept1) < args.min_poses + args.holdout:
        raise SystemExit(f'kept {len(kept1)} poses; need at least {args.min_poses + args.holdout}')
    fit = slice(0, len(kept1) - args.holdout)
    cal = calibrate(kept1[fit], kept2[fit], pattern, args.square_mm, sizes[0], sizes[1])
    obj_fit = [board_points(pattern, args.square_mm)] * fit.stop
    mono_flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_PRINCIPAL_POINT
        | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K3
    )
    init_k = lambda sz: np.array([[float(sz[0]), 0.0, sz[0] / 2.0], [0.0, float(sz[0]), sz[1] / 2.0], [0.0, 0.0, 1.0]])
    rms1 = float(cv2.calibrateCamera(obj_fit, kept1[fit], sizes[0], init_k(sizes[0]), None, flags=mono_flags)[0])
    rms2 = float(cv2.calibrateCamera(obj_fit, kept2[fit], sizes[1], init_k(sizes[1]), None, flags=mono_flags)[0])
    fit_errs = [round(e, 2) for e in pose_errors(cal, kept1[fit], kept2[fit], pattern)]
    hold_errs = [round(e, 2) for e in pose_errors(cal, kept1[fit.stop:], kept2[fit.stop:], pattern)]
    held = float(np.mean([e for e in hold_errs if np.isfinite(e)])) if hold_errs else float('nan')
    cal.save(args.out)
    np.savez(
        args.out.with_suffix('.corners.npz'),
        corners1=np.asarray(kept1, np.float32),
        corners2=np.asarray(kept2, np.float32),
        size1=np.asarray(sizes[0], np.int32),
        size2=np.asarray(sizes[1], np.int32),
        pattern=np.asarray(pattern, np.int32),
        square_mm=np.float64(args.square_mm),
    )
    meta = dict(created=datetime.now().isoformat(timespec='seconds'), cam1=args.cam1, cam2=args.cam2,
                pattern=list(pattern), square_mm=args.square_mm, poses_fit=fit.stop, poses_holdout=args.holdout,
                rms1_px=round(rms1, 3), rms2_px=round(rms2, 3), rms_px=cal.rms,
                holdout_mean_reproj_px=held, baseline_mm=cal.baseline_mm,
                fit_pose_reproj_px=fit_errs, holdout_pose_reproj_px=hold_errs)
    args.out.with_suffix('.meta.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
    print(json.dumps(meta, indent=2))


if __name__ == '__main__':
    main()
