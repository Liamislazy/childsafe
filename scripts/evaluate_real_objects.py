"""Evaluate internet-trained ChildSafe models on real home webcam object photos (domain-shift audit).

    # From scripts/label_tool.py manifest (recommended: capture real household objects without people)
    python scripts/evaluate_real_objects.py --data data/detector --manifest own_manifest.csv --split test

    # Or from a plain folder of images + YOLO .txt files (subfolders act as lighting/condition tags)
    python scripts/evaluate_real_objects.py --images data/real_objects/test --classes configs/hazard_classes.yaml

Measures both:
  1. Boxed crop classification (ObjectClassifier): danger recall, false danger on harmless items, accuracy.
  2. Whole-image detection (SegmentationDetector): recall at IoU >= 0.5, hazard detection recall,
     and false hazard boxes per 100 background/harmless images — broken down by class, condition,
     and ground-truth object pixel size (<= 60 px, 60-120 px, > 120 px).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from childsafe.config import live_checkpoint, load_config
from childsafe.vision.tracking import iou

IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.webp', '.bmp'}
HAZARD_CLASSES = frozenset({
    'knife', 'fork', 'scissors', 'pen', 'pencil', 'chopsticks', 'coin', 'button_battery',
    'cylindrical_battery', 'screw', 'nail', 'safety_pin', 'needle', 'marble', 'pill',
    'razor', 'small_toy_piece', 'heater', 'socket',
})
HARMLESS_CLASSES = frozenset({
    'cup', 'bowl', 'spoon', 'bottle', 'fruit', 'food', 'toy', 'book', 'teddy_bear', 'other',
})


def load_class_names(path: Path) -> dict[int, str]:
    path = Path(path)
    if path.suffix.lower() in ('.yaml', '.yml'):
        raw = yaml.safe_load(path.read_text(encoding='utf-8'))
        names = raw['names'] if isinstance(raw, dict) and 'names' in raw else raw
        if isinstance(names, list):
            return {i: str(n) for i, n in enumerate(names)}
        return {int(k): str(v) for k, v in names.items()}
    lines = [line.strip() for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
    return {i: name for i, name in enumerate(lines)}


def read_yolo_boxes(label_path: Path, width: int, height: int, names: dict[int, str]) -> list[dict]:
    if not label_path.is_file():
        return []
    boxes = []
    for line in label_path.read_text(encoding='utf-8').splitlines():
        parts = line.split()
        if len(parts) < 5:
            continue
        cls_id = int(parts[0])
        xc, yc, bw, bh = map(float, parts[1:5])
        x0 = max(0.0, (xc - bw / 2.0) * width)
        y0 = max(0.0, (yc - bh / 2.0) * height)
        x1 = min(float(width), (xc + bw / 2.0) * width)
        y1 = min(float(height), (yc + bh / 2.0) * height)
        side = max(x1 - x0, y1 - y0)
        boxes.append(dict(
            label=names.get(cls_id, str(cls_id)),
            box=(x0, y0, x1, y1),
            side_px=float(side),
            size_bucket='<=60px' if side <= 60 else ('60-120px' if side <= 120 else '>120px'),
        ))
    return boxes


def load_samples_from_manifest(data_root: Path, manifest_name: str, split: str | None) -> list[dict]:
    manifest = data_root / manifest_name
    if not manifest.is_file():
        raise SystemExit(f'missing manifest {manifest}')
    samples = []
    with manifest.open(encoding='utf-8-sig', newline='') as fh:
        for row in csv.DictReader(fh):
            if row.get('verdict') == 'reject':
                continue
            if split and row.get('split') and row['split'] != split:
                continue
            img_path = Path(row['image'])
            if not img_path.is_absolute():
                img_path = data_root / img_path
            if not img_path.is_file():
                continue
            label_path = img_path.with_suffix('.txt')
            if not label_path.is_file():
                alt = img_path.parent.parent / 'labels' / img_path.with_suffix('.txt').name
                if alt.is_file():
                    label_path = alt
            cond = row.get('condition') or row.get('group_id') or img_path.parent.name
            samples.append(dict(image=img_path, label=label_path, condition=str(cond)))
    return samples


def load_samples_from_folder(images_root: Path) -> list[dict]:
    samples = []
    for path in sorted(Path(images_root).rglob('*')):
        if path.suffix.lower() not in IMAGE_EXTS:
            continue
        cond = path.parent.name if path.parent != Path(images_root) else 'default'
        label_path = path.with_suffix('.txt')
        samples.append(dict(image=path, label=label_path, condition=cond))
    return samples


def evaluate_records(samples: list[dict], names: dict[int, str], *, detector=None, classifier=None,
                     iou_threshold: float = 0.5, unsafe_threshold: float = 0.7) -> dict:
    """Run detector and/or classifier over real photos and return structured breakdown."""
    gt_records = []
    false_hazard_boxes = 0
    background_images = 0

    for sample in samples:
        bgr = cv2.imread(str(sample['image']))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        gt_boxes = read_yolo_boxes(sample['label'], w, h, names)
        has_hazard = any(b['label'] in HAZARD_CLASSES for b in gt_boxes)
        if not has_hazard:
            background_images += 1

        dets = detector.detect(rgb) if detector is not None else []
        obj_dets = [d for d in dets if getattr(d, 'label', '') != 'person']

        if not has_hazard:
            false_hazard_boxes += sum(1 for d in obj_dets if getattr(d, 'label', '') in HAZARD_CLASSES)

        for gt in gt_boxes:
            is_hazard = gt['label'] in HAZARD_CLASSES
            matched = [d for d in obj_dets if iou(d.box, gt['box']) >= iou_threshold]
            det_found = bool(matched)
            det_hazard = any(getattr(d, 'label', '') in HAZARD_CLASSES for d in matched)
            det_exact = any(getattr(d, 'label', '') == gt['label'] for d in matched)

            clf_unsafe = None
            clf_class = ''
            if classifier is not None:
                x0, y0, x1, y1 = (int(round(v)) for v in gt['box'])
                if x1 - x0 > 4 and y1 - y0 > 4:
                    res = classifier(rgb, (x0, y0, x1, y1)) or {}
                    clf_class = str(res.get('obj_class', ''))
                    clf_unsafe = float(res.get('p_unsafe_cal', 0.0)) >= unsafe_threshold

            gt_records.append(dict(
                image=sample['image'].name,
                condition=sample['condition'],
                label=gt['label'],
                is_hazard=is_hazard,
                size_bucket=gt['size_bucket'],
                side_px=round(gt['side_px'], 1),
                det_found=det_found,
                det_hazard=det_hazard,
                det_exact=det_exact,
                clf_unsafe=clf_unsafe,
                clf_class=clf_class,
            ))

    def _agg(rows: list[dict]) -> dict:
        n = len(rows)
        haz = [r for r in rows if r['is_hazard']]
        safe = [r for r in rows if not r['is_hazard']]
        clf_haz = [r for r in haz if r['clf_unsafe'] is not None]
        clf_safe = [r for r in safe if r['clf_unsafe'] is not None]
        return dict(
            objects=n,
            hazard_objects=len(haz),
            harmless_objects=len(safe),
            det_any_recall=round(sum(r['det_found'] for r in rows) / n, 4) if n else None,
            det_hazard_recall=round(sum(r['det_hazard'] for r in haz) / len(haz), 4) if haz else None,
            det_exact_recall=round(sum(r['det_exact'] for r in rows) / n, 4) if n else None,
            clf_hazard_recall=round(sum(bool(r['clf_unsafe']) for r in clf_haz) / len(clf_haz), 4) if clf_haz else None,
            clf_false_danger=round(sum(bool(r['clf_unsafe']) for r in clf_safe) / len(clf_safe), 4) if clf_safe else None,
        )

    by_class = {k: _agg([r for r in gt_records if r['label'] == k]) for k in sorted({r['label'] for r in gt_records})}
    by_condition = {k: _agg([r for r in gt_records if r['condition'] == k]) for k in sorted({r['condition'] for r in gt_records})}
    by_size = {k: _agg([r for r in gt_records if r['size_bucket'] == k]) for k in ('<=60px', '60-120px', '>120px')
               if any(r['size_bucket'] == k for r in gt_records)}

    return dict(
        images=len(samples),
        background_images=background_images,
        false_hazard_boxes_on_background=false_hazard_boxes,
        false_hazard_per_100_background=round(100.0 * false_hazard_boxes / background_images, 2) if background_images else None,
        overall=_agg(gt_records),
        by_class=by_class,
        by_condition=by_condition,
        by_size=by_size,
    )


def format_markdown(summary: dict) -> str:
    ov = summary['overall']
    fmt = lambda v: f'{v * 100:.1f}%' if v is not None else '—'
    lines = [
        '# Đánh giá độ tụt miền trên ảnh đồ vật thật tại nhà',
        '',
        f"- Tổng ảnh: **{summary['images']}** (ảnh nền/không vật nguy hiểm: **{summary['background_images']}**) | Tổng vật có nhãn: **{ov['objects']}** (nguy hiểm: {ov['hazard_objects']}, vô hại: {ov['harmless_objects']})",
        f"- Toàn khung (detector): tìm thấy vật **{fmt(ov['det_any_recall'])}**, gọi đúng nguy hiểm **{fmt(ov['det_hazard_recall'])}**, khung nguy hiểm báo nhầm trên 100 ảnh nền: **{summary['false_hazard_per_100_background']}**",
        f"- Ảnh cắt sẵn (classifier): gọi đúng nguy hiểm **{fmt(ov['clf_hazard_recall'])}**, vật vô hại bị gọi nhầm nguy hiểm **{fmt(ov['clf_false_danger'])}**",
        '',
    ]
    for title, bucket in (('Theo điều kiện ánh sáng/bối cảnh', summary['by_condition']),
                          ('Theo kích thước vật (px)', summary['by_size']),
                          ('Theo từng loại vật', summary['by_class'])):
        if not bucket:
            continue
        lines += [
            f'## {title}',
            '| Nhóm | Số vật | Detector tìm thấy | Detector nguy hiểm | Classifier nguy hiểm | Classifier báo nhầm |',
            '|---|---:|---:|---:|---:|---:|',
        ]
        for key, st in bucket.items():
            lines.append(f"| `{key}` | {st['objects']} | {fmt(st['det_any_recall'])} | {fmt(st['det_hazard_recall'])} | {fmt(st['clf_hazard_recall'])} | {fmt(st['clf_false_danger'])} |")
        lines.append('')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', type=Path, help='root folder containing --manifest (from scripts/label_tool.py)')
    ap.add_argument('--manifest', default='own_manifest.csv')
    ap.add_argument('--split', choices=['dev', 'test', 'val', 'train'], help='optional split filter in manifest')
    ap.add_argument('--images', type=Path, help='plain folder of images + YOLO .txt files')
    ap.add_argument('--classes', type=Path, default=ROOT / 'configs/hazard_classes.yaml')
    ap.add_argument('--ckpt', type=Path, help='classifier checkpoint (default: live checkpoint)')
    ap.add_argument('--no-detector', action='store_true')
    ap.add_argument('--no-classifier', action='store_true')
    ap.add_argument('--config', type=str)
    ap.add_argument('--out', type=Path, default=Path('outputs/real_domain_shift'))
    args = ap.parse_args()

    if not args.data and not args.images:
        ap.error('pass --data (with --manifest) or --images')
    names = load_class_names(args.classes)
    samples = (load_samples_from_manifest(args.data, args.manifest, args.split)
               if args.data else load_samples_from_folder(args.images))
    if not samples:
        raise SystemExit('no labelled images found')

    cfg = load_config(args.config)
    detector = None
    if not args.no_detector:
        from childsafe.vision.detection import SegmentationDetector, select_weights
        dc = cfg.get('detector', {})
        detector = SegmentationDetector(select_weights(dc), dc.get('min_conf', .5),
                                        object_confidence=dc.get('object_min_conf'),
                                        device=dc.get('device', 'auto'), imgsz=dc.get('imgsz', 640))
    classifier = None
    if not args.no_classifier:
        from childsafe.vision.object_classifier import ObjectClassifier
        classifier = ObjectClassifier(args.ckpt or live_checkpoint())

    summary = evaluate_records(samples, names, detector=detector, classifier=classifier)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    md = format_markdown(summary)
    (args.out / 'report.md').write_text(md, encoding='utf-8')
    print(md)
    print(f'Wrote {args.out / "report.md"}')


if __name__ == '__main__':
    main()
