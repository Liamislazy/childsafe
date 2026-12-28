"""Can this laptop run two cameras, and how far apart in time are they? (plan: 23/12)

    python scripts/measure_two_cameras.py --cam-a 0 --cam-b 1 --kind doll --out outputs/23
    python scripts/measure_two_cameras.py --cam-a 0 --cam-b 1 --kind adult --consent-confirmed ...

Runs the pipeline on A alone, B alone, then both (--repeats x --seconds each) in the same scene and
writes numbers only: tai.csv (load) and dong_bo.csv (sync). For sync, show BOTH cameras a light or
a screen that flips between black and white at irregular moments (e.g. a phone, not a fixed blink:
a regular blink can match one whole period off). No image or video is written.
"""
import argparse
import csv
from pathlib import Path
import time

import cv2
import numpy as np

from childsafe.config import MOBILENET_CHECKPOINT, load_config
from childsafe.runtime.pairing import PairBuffer, estimate_offset
from childsafe.runtime.source import VideoSource


class LightTap:
    """Wraps a capture and notes each frame's arrival time and mean brightness."""
    def __init__(self, cap):
        self.cap, self.times, self.light = cap, [], []

    def read(self):
        ok, frame = self.cap.read()
        if ok and frame is not None:
            self.times.append(time.perf_counter())
            self.light.append(float(frame[::16, ::16].mean()))
        return ok, frame

    def __getattr__(self, name):
        return getattr(self.cap, name)


def summarise(received, finished, seconds, stale_s, lost_s=1.):
    """Load numbers of one camera from arrival and finish times of its processed frames."""
    if len(received) < 2:
        return dict(processed=len(received), fps=len(received) / seconds, p90_gap_ms='', stale_pct='', lost_s=seconds)
    gaps, age = np.diff(received), np.asarray(finished) - np.asarray(received)
    return dict(processed=len(received), fps=round(len(received) / seconds, 2),
                p90_gap_ms=round(float(np.percentile(gaps, 90)) * 1000, 1),
                stale_pct=round(float((age > stale_s).mean()) * 100, 1),
                lost_s=round(float(gaps[gaps > lost_s].sum()), 2))


def run(cams, pipes, seconds, args):
    """Process the newest frame of each camera in turn for `seconds`."""
    taps, sources, sizes = {}, {}, {}
    try:
        for name in cams:
            src = VideoSource(cams[name], args.width, args.height, fps=getattr(args, 'fps', 30))
            def factory(index, src=src, name=name):
                tap = LightTap(src._capture(index))
                if name in taps:                            # reconnected: keep the earlier history
                    tap.times, tap.light = taps[name].times, taps[name].light
                taps[name] = tap
                return tap
            src.capture_factory = factory
            sources[name] = src.start()
            pipes[name].reset()
        time.sleep(args.warmup)
        rec = {n: ([], [], [], [], []) for n in cams}         # received, finished, mouth, object, taken
        for name in cams:                                    # read before close() releases the camera
            if name in taps:
                sizes[name] = f'{int(taps[name].get(cv2.CAP_PROP_FRAME_WIDTH))}x{int(taps[name].get(cv2.CAP_PROP_FRAME_HEIGHT))}'
        start = time.perf_counter()
        while time.perf_counter() - start < seconds:
            for name in cams:
                p = sources[name].read(timeout=.02)
                if p is None or not p.source_ok or p.frame is None or p.received_t < start:
                    continue
                taken = time.perf_counter()
                _, _, out = pipes[name].process(cv2.cvtColor(p.frame, cv2.COLOR_BGR2RGB), p.received_t)
                rows = out['feature_rows']
                for store, value in zip(rec[name], (p.received_t, time.perf_counter(),
                                                    any(r.get('mouth_visible') for r in rows),
                                                    any(r.get('object_present') for r in rows), taken)):
                    store.append(value)
        return rec, taps, sizes
    finally:
        for s in sources.values():
            s.close()


def pair_stats(ta, taken, tb, offset_s, max_gap_s, tb_proc=None, tb_finished=None):
    """Pair each processed A frame with a B frame that had arrived when A was taken, one to one.

    Also reports the unfiltered nearest-frame gap (`raw_p90_abs_gap_ms`) and `rejected_pct` so the
    p90 gap after the `max_gap_s` filter cannot hide high rejection or drift. When processed B
    timestamps are given, reports how often a processed B frame exists within `max_gap_s` and its
    finish delay relative to A's arrival time.
    """
    from childsafe.runtime.source import FramePacket
    buf = PairBuffer(max_gap_s, offset_s, size=12)
    b_all = np.asarray(sorted(tb), float)
    waiting, gaps, raw_gaps = iter(b_all.tolist()), [], []
    b = next(waiting, None)
    for t, now in zip(ta, taken):
        while b is not None and b <= now:
            buf.add(FramePacket(True, b, 1))
            b = next(waiting, None)
        if len(b_all):
            avail = b_all[b_all <= now]
            if len(avail):
                raw_gaps.append(float(np.min(np.abs(avail - offset_s - t))))
        match, gap = buf.match(FramePacket(True, t, 1))
        if match is not None:
            gaps.append(gap)
    pair_pct = round(100 * len(gaps) / max(1, len(ta)), 1)
    p90 = round(float(np.percentile(np.abs(gaps), 90)) * 1000, 1) if gaps else ''
    raw_p90 = round(float(np.percentile(raw_gaps, 90)) * 1000, 1) if raw_gaps else ''
    out = dict(a_frames=len(ta), pairs=len(gaps), pair_pct=pair_pct,
               rejected_pct=round(100 * (len(ta) - len(gaps)) / max(1, len(ta)), 1),
               p90_abs_gap_ms=p90, raw_p90_abs_gap_ms=raw_p90)
    if tb_proc is not None and tb_finished is not None and len(tb_proc):
        bp, bf = np.asarray(tb_proc, float), np.asarray(tb_finished, float)
        delays = []
        for t in ta:
            idx = int(np.argmin(np.abs(bp - offset_s - t)))
            if abs(bp[idx] - offset_s - t) <= max_gap_s:
                delays.append(max(0., float(bf[idx] - t)))
        out['b_processed_pair_pct'] = round(100 * len(delays) / max(1, len(ta)), 1)
        out['b_ready_delay_p90_ms'] = round(float(np.percentile(delays, 90)) * 1000, 1) if delays else ''
    return out


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise SystemExit(f'{path} exists; use a new --out so earlier measurements are kept')
    with open(path, 'w', newline='', encoding='utf-8') as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    print(path)


def main():
    from childsafe.pipeline import FramePipeline
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cam-a', type=int, default=0); ap.add_argument('--cam-b', type=int, default=1)
    ap.add_argument('--seconds', type=float, default=60.); ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--warmup', type=float, default=3.)
    ap.add_argument('--width', type=int, default=1280); ap.add_argument('--height', type=int, default=720)
    ap.add_argument('--fps', type=int, default=30, help='capture FPS (use 10-15 with 640x480/640x360 on shared USB 2.0 hubs)')
    ap.add_argument('--max-gap-ms', type=float, default=50., help='pairing limit (untuned)')
    ap.add_argument('--kind', choices=['adult', 'doll'], required=True)
    ap.add_argument('--consent-confirmed', action='store_true')
    ap.add_argument('--ckpt', type=Path, default=MOBILENET_CHECKPOINT)
    ap.add_argument('--out', type=Path, default=Path('outputs/23'))
    args = ap.parse_args()
    if args.kind == 'adult' and not args.consent_confirmed:
        raise SystemExit('an adult on camera needs written consent: add --consent-confirmed once you have it')
    if (args.out / 'tai.csv').exists() or (args.out / 'dong_bo.csv').exists():
        raise SystemExit(f'{args.out} already has results; choose a new --out')
    cfg = load_config()
    cfg['age_group']['enabled'] = False
    stale = cfg['runtime']['stale_frame_s']
    cams = {'A': args.cam_a, 'B': args.cam_b}
    first = FramePipeline(cfg, args.ckpt)
    if hasattr(first, 'detector') and hasattr(first, 'classifier'):
        from childsafe.web.two_cameras import share_networks
        share_networks(first)
        second = FramePipeline(cfg, None, detector=first.detector, classifier=first.classifier)
        second.provenance = first.provenance
        second.missed_objects = getattr(first, 'missed_objects', None)
    else:
        second = FramePipeline(cfg, args.ckpt)
    pipes = {'A': first, 'B': second}
    load, sync = [], []
    try:
        blank = np.zeros((args.height, args.width, 3), np.uint8)
        for pipe in pipes.values():                          # model start-up is not camera load
            for _ in range(3):
                pipe.process(blank, time.perf_counter())
        for rep in range(1, args.repeats + 1):
            for mode in ('A', 'B', 'AB'):
                rec, taps, sizes = run({n: cams[n] for n in mode}, pipes, args.seconds, args)
                for n in mode:
                    received, finished, mouth, obj, _ = rec[n]
                    tap = taps.get(n)
                    load.append(dict(repeat=rep, mode=mode, camera=n, seconds=args.seconds, size=sizes.get(n, ''),
                                     captured=len(tap.times) if tap else 0,
                                     **summarise(received, finished, args.seconds, stale),
                                     mouth_frames=sum(mouth), object_frames=sum(obj)))
                    print(load[-1])
                if mode == 'AB' and len(taps) == 2:
                    a, b = taps['A'], taps['B']
                    offset, corr = estimate_offset(a.times, a.light, b.times, b.light)
                    ok = np.isfinite(offset)
                    sync.append(dict(repeat=rep, offset_ms=round(offset * 1000, 1) if ok else '', light_corr=round(corr, 3),
                                     **pair_stats(rec['A'][0], rec['A'][4], b.times, offset if ok else 0.,
                                                  args.max_gap_ms / 1000, rec['B'][0], rec['B'][1]),
                                     note='' if ok else 'offset not measured: gaps ignore camera delay'))
                    print(sync[-1])
    finally:
        for p in pipes.values():
            p.close()
    write(args.out / 'tai.csv', load)
    if sync:
        write(args.out / 'dong_bo.csv', sync)


if __name__ == '__main__':
    main()
