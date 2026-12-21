"""Score labelled adult/doll trial videos: full system vs distance-only baseline and ablations.

    python scripts/run_trials.py --root data/trials --split dev
    python scripts/run_trials.py --root data/trials --split test --final     # once, after freezing config

Folder: videos.csv (video,split,subject,condition,consent), labels.csv (video,start,end,label,activity)
and the video files. Frames are sampled at --rate per second, the speed the live demo reaches, so the
score is not better than what the laptop can do. Videos are read only; outputs hold numbers, no images.
"""
import argparse
import json
from datetime import datetime
from pathlib import Path

import cv2
import pandas as pd

from childsafe.config import load_config
from childsafe.evaluation.sessions import code_hash, config_hash, file_hash
from childsafe.evaluation.trials import compare, markdown, validate
from childsafe.pipeline import FramePipeline

VIDEO_EXT = ('.mp4', '.mov', '.webm', '.mkv', '.avi')


def extract(path, cfg, ckpt, rate):
    """Per-person feature rows at `rate` frames/s of video time, and the video duration."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f'cannot open {path}')
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.
    pipe, rows, i, due = FramePipeline(cfg, ckpt), [], 0, 0.
    try:
        while cap.grab():
            t = i / fps
            i += 1
            if t + 1e-9 < due:
                continue
            due += 1 / rate
            ok, frame = cap.retrieve()
            if not ok:
                break
            _, _, out = pipe.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), t)
            rows.extend({**f, 'video': path.stem} for f in out['feature_rows'])
    finally:
        pipe.close()
        cap.release()
    return pd.DataFrame(rows), i / fps


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=Path('data/trials'))
    ap.add_argument('--split', choices=['dev', 'test'], required=True)
    ap.add_argument('--ckpt', type=Path, help='classifier best.pt; default: the one the demo uses')
    ap.add_argument('--config')
    ap.add_argument('--rate', type=float, default=4.5, help='frames/s; default: live webcam rate measured 2026-12-06')
    ap.add_argument('--final', action='store_true', help='required for the test split; every run is recorded')
    ap.add_argument('--out', type=Path, default=Path('outputs/trials'))
    args = ap.parse_args()
    if args.split == 'test' and not args.final:
        raise SystemExit('The test split is for the final result only: freeze the config on dev, then add --final.')
    if args.rate <= 0:
        raise SystemExit('--rate must be positive')
    videos, labels = pd.read_csv(args.root / 'videos.csv'), pd.read_csv(args.root / 'labels.csv')
    videos['video'], labels['video'] = videos.video.astype(str), labels.video.astype(str)
    validate(videos, labels)
    if args.ckpt is None:
        from web_demo import DEFAULT
        args.ckpt = next((p for p in DEFAULT.values() if p.exists()), None)
    if args.ckpt is None or not args.ckpt.is_file():
        raise SystemExit('classifier checkpoint not found; pass --ckpt')
    cfg = load_config(args.config)
    cfg.setdefault('age_group', {})['enabled'] = False      # adults act out the child
    args.out.mkdir(parents=True, exist_ok=True)
    chosen, records = videos[videos.split == args.split], []
    if chosen.empty:
        raise SystemExit(f'no {args.split} videos')
    for name in chosen.video:
        path = next((args.root / (name + e) for e in VIDEO_EXT if (args.root / (name + e)).is_file()), None)
        if path is None:
            raise SystemExit(f'video file not found: {args.root / name}')
        print('processing', name, flush=True)
        features, duration = extract(path, cfg, str(args.ckpt), args.rate)
        features.to_csv(args.out / f'{name}.features.csv', index=False)
        features = pd.read_csv(args.out / f'{name}.features.csv')     # score exactly what is archived
        records.append(dict(video=name, features=features, labels=labels[labels.video == name], duration=duration))
    result = compare(records, cfg)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    meta = dict(created=stamp, split=args.split, rate=args.rate, videos=chosen.to_dict('records'),
                config_sha256=config_hash(cfg), code_sha256=code_hash(), classifier_sha256=file_hash(args.ckpt),
                labels_sha256=file_hash(args.root / 'labels.csv'))
    stem = args.out / f'{args.split}_{stamp}'
    stem.with_suffix('.json').write_text(json.dumps(dict(meta=meta, systems=result), ensure_ascii=False, indent=1), encoding='utf8')
    text = markdown(result, f'Kết quả thử nghiệm ({args.split}, {len(records)} video, '
                            f'{chosen.subject.nunique()} người, {args.rate:g} khung/giây)')
    stem.with_suffix('.md').write_text(text, encoding='utf8')
    print(stem.with_suffix('.md'))


if __name__ == '__main__':
    main()
