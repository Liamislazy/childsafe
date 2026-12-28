"""Check a calibration on new positions, against a ruler (plan: 23/12). Writes numbers only.

    python scripts/check_stereo.py --calibration outputs/stereo/B1.json --layout B1 --moves-mm 0 100 200 --out outputs/23

Hold the checkerboard still at the first mark and press SPACE, then move it by the ruler to each next
distance in --moves-mm (measured from the first mark, same corner of the board) and press SPACE.
Do not reuse poses from the calibration. For each position, sai_so.csv gets
  reproj_px   worst corner error when the 3-D corners are projected back into both images
  error_mm    larger of: board corner distances vs the board, and board movement vs the ruler
Repeat with another --layout for the second position of camera B: rows are appended.
"""
import argparse
import csv
import datetime
from pathlib import Path

import cv2

from childsafe.vision.stereo import StereoCalibration, board_check, find_corners

FIELDS = ['time', 'layout', 'position', 'move_mm', 'measured_move_mm', 'reproj_px', 'board_error_mm', 'move_error_mm',
          'error_mm', 'depth_mm']


def main():
    from calibrate_stereo import open_camera
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--calibration', type=Path, required=True); ap.add_argument('--layout', required=True)
    ap.add_argument('--moves-mm', type=float, nargs='+', required=True)
    ap.add_argument('--cam1', type=int, default=0); ap.add_argument('--cam2', type=int, default=1)
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--pattern', default='9x6'); ap.add_argument('--out', type=Path, default=Path('outputs/23'))
    args = ap.parse_args()
    if args.moves_mm[0] != 0:
        raise SystemExit('--moves-mm must start with 0 (the first mark)')
    pattern = tuple(int(v) for v in args.pattern.lower().split('x'))
    cal = StereoCalibration.load(args.calibration)
    caps = [open_camera(args.cam1, *cal.size1, args.fps), open_camera(args.cam2, *cal.size2, args.fps)]
    rows, first = [], None
    try:
        while len(rows) < len(args.moves_mm):
            for cap in caps:
                cap.grab()
            frames = [cap.retrieve()[1] for cap in caps]
            if any(f is None for f in frames):
                continue
            for f, size in zip(frames, (cal.size1, cal.size2)):
                if (f.shape[1], f.shape[0]) != tuple(size):
                    raise SystemExit(f'camera gives {f.shape[1]}x{f.shape[0]}, calibrated at {size}: recalibrate')
            found = [find_corners(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), pattern) for f in frames]
            ready = all(c is not None for c in found)
            panel = cv2.hconcat([cv2.resize(f, (640, 360)) for f in frames])
            text = f'mark {args.moves_mm[len(rows)]:.0f} mm: ' + ('hold still, SPACE' if ready else 'board not seen by both')
            cv2.putText(panel, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, .8, (0, 255, 255), 2)
            cv2.imshow('ChildSafe stereo check (Q to stop)', panel)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key != ord(' ') or not ready:
                continue
            r = board_check(cal, *found, pattern)
            if r is None:
                print('corners could not be placed in 3-D; try again')
                continue
            move = args.moves_mm[len(rows)]
            corner = r.pop('corner_xyz')
            first = corner if first is None else first
            moved = float(((corner - first) ** 2).sum() ** .5)
            error = abs(moved - move)
            rows.append(dict(time=datetime.datetime.now().isoformat(timespec='seconds'), layout=args.layout,
                             position=len(rows) + 1, move_mm=move, measured_move_mm=round(moved, 2),
                             move_error_mm=round(error, 2), error_mm=round(max(error, r['board_error_mm']), 2),
                             **{k: round(v, 2) for k, v in r.items()}))
            print(rows[-1])
    finally:
        for cap in caps:
            cap.release()
        cv2.destroyAllWindows()
    if rows:
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / 'sai_so.csv'
        new = not path.exists()
        with open(path, 'a', newline='', encoding='utf-8') as fh:
            w = csv.DictWriter(fh, FIELDS)
            if new:
                w.writeheader()
            w.writerows(rows)
        print(path, f'({len(rows)}/{len(args.moves_mm)} positions)')


if __name__ == '__main__':
    main()
