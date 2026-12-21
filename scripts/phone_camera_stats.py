"""Collect live-camera timing from an Android phone running the ChildSafe camera (USB debugging on).

The app logs one JSON line every 10 s under the logcat tag ChildSafeStats (CameraStats.kt): numbers
only, never images. This script clears the log, collects for --seconds while you use the phone as
the camera, prints a summary and saves every line to outputs/phone_stats/ (git-ignored).

    .venv\\Scripts\\python scripts\\phone_camera_stats.py --seconds 120 --label "POCO X7 Pro, 1 nguoi, trong nha"
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]


def adb_path() -> str:
    roots = [os.environ.get('ANDROID_HOME'), os.environ.get('ANDROID_SDK_ROOT'),
             str(Path(os.environ.get('LOCALAPPDATA', '')) / 'Android' / 'Sdk'),
             str(Path.home() / 'AppData' / 'Local' / 'Android' / 'Sdk')]
    for root in filter(None, roots):
        candidate = Path(root) / 'platform-tools' / 'adb.exe'
        if candidate.is_file():
            return str(candidate)
    return 'adb'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=int, default=120)
    ap.add_argument('--label', default='', help='device and conditions, stored with the numbers')
    ap.add_argument('--adb', help='path to adb.exe when it is not in the usual Android SDK folders')
    args = ap.parse_args()
    adb = args.adb or adb_path()
    devices = subprocess.run([adb, 'devices', '-l'], capture_output=True, text=True).stdout.splitlines()[1:]
    devices = [d for d in devices if d.strip() and ' device ' in d + ' ']
    if not devices:
        raise SystemExit('No phone found. Turn on USB debugging, plug in the cable and allow this computer.')
    print('phone:', devices[0].split(' model:')[-1].split()[0] if ' model:' in devices[0] else devices[0])
    subprocess.run([adb, 'logcat', '-c'], check=True)
    print(f'collecting {args.seconds} s: start the camera on the phone now')
    proc = subprocess.Popen([adb, 'logcat', '-v', 'raw', '-s', 'ChildSafeStats:I'],
                            stdout=subprocess.PIPE, text=True, encoding='utf-8', errors='replace')
    rows, end = [], time.time() + args.seconds
    try:
        while time.time() < end:
            line = proc.stdout.readline()
            if not line:
                break
            line = line.strip()
            if line.startswith('{'):
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                rows.append(row)
                print(f"{row['kind']}: {row['frames']} frames, {row['fps']} fps, total p50 {row['total_ms']['p50']} ms,"
                      f" p95 {row['total_ms']['p95']} ms, over 250 ms: {row['over_250ms']}")
    finally:
        proc.terminate()
    windows = [r for r in rows if r['kind'] == 'window']
    if not windows:
        raise SystemExit('No timing lines received. Is the camera running in the ChildSafe app (build with CameraStats)?')
    summary = dict(label=args.label, windows=len(windows), backend=windows[-1].get('backend', ''),
                   fps_median=statistics.median(w['fps'] for w in windows),
                   total_ms_p50_median=statistics.median(w['total_ms']['p50'] for w in windows),
                   total_ms_p95_max=max(w['total_ms']['p95'] for w in windows),
                   engine_ms_p50_median=statistics.median(w['engine_ms']['p50'] for w in windows),
                   frames=sum(w['frames'] for w in windows), over_250ms=sum(w['over_250ms'] for w in windows))
    out = ROOT / 'outputs' / 'phone_stats'
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"stats_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(dict(summary=summary, lines=rows), ensure_ascii=False, indent=1), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print('saved', path)


if __name__ == '__main__':
    main()
