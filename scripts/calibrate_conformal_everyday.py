"""Calibrate & evaluate object-level split and PAC Conformal Risk Control on real everyday + ChildSUn models.

    # Fit gate on dev + ChildSUn val only (safe to iterate on dev):
    python scripts/calibrate_conformal_everyday.py --ckpt outputs/everyday/live_gpu/best.pt --fit

    # One-shot final audit on held-out test + coco + ChildSUn test:
    python scripts/calibrate_conformal_everyday.py --ckpt outputs/everyday/live_gpu/best.pt --final

Operationalizes docs/visef/kien_truc.md & src/childsafe/classifier/conformal.py on REAL trained checkpoints:
  - Compares fixed reject_threshold (0.70), naive image-level conformal (alpha=0.05),
    object-level split conformal (alpha=0.05), and object-level PAC conformal (alpha=0.05, delta=0.05).
  - Groups by physical object/photo (`image` in Everyday; `source_id` / `group` in ChildSUn) so
    correlated views never leak across objects.
  - Saves `conformal_gate.json` next to `--ckpt` when `--fit` is passed (for opt-in runtime use).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]

from childsafe.classifier.calibration import softmax
from childsafe.classifier.conformal import ObjectConformalGate
from childsafe.config import load_config
from childsafe.data.everyday import WholePictures
from childsafe.vision.object_classifier import ObjectClassifier

DANGEROUS = ('fork', 'knife', 'scissors', 'pen', 'coin', 'heater', 'socket')
DATA = ROOT / 'data/external/everyday'


@torch.no_grad()
def predict_childsun(clf: ObjectClassifier, split_part: str) -> pd.DataFrame:
    cfg = load_config()
    splits = pd.read_csv(cfg['paths']['splits'])
    sub = splits[splits['split_group'] == split_part].reset_index(drop=True)
    root = Path(cfg['paths']['raw_data'])
    paths = [root / p for p in sub['path']]
    ds = WholePictures(paths, np.zeros(len(paths), int), train=False)
    probs = []
    for x, _ in DataLoader(ds, batch_size=128, num_workers=2):
        logits, _ = clf.forward(x)
        probs.append(softmax(logits, clf.temperature))
    p = np.concatenate(probs, axis=0)
    p_unsafe = p[:, clf.unsafe].sum(1)
    y_unsafe = sub['category'].isin(DANGEROUS).to_numpy()
    obj_ids = [f'cs_{g}' for g in sub['group'].to_numpy()]
    return pd.DataFrame(dict(source='childsun', part=split_part, obj_id=obj_ids,
                             category=sub['category'].to_numpy(), y_unsafe=y_unsafe, p_unsafe=p_unsafe))


def predict_everyday(clf: ObjectClassifier, part: str) -> pd.DataFrame:
    from evaluate_everyday import ask
    wide = DATA / 'around' if (DATA / 'around/crops.csv').exists() else DATA
    folder = wide if clf.context else DATA
    crops = pd.read_csv(folder / 'crops.csv')
    rows = crops[crops['part'] == part].reset_index(drop=True)
    if not len(rows):
        return pd.DataFrame(columns=['source', 'part', 'obj_id', 'category', 'y_unsafe', 'p_unsafe'])
    p, _ = ask({'net': clf}, rows, folder, part)['net']
    p_unsafe = p[:, clf.unsafe].sum(1)
    y_unsafe = rows['object'].isin(DANGEROUS).to_numpy()
    # Group by (image, object) so multiple crops of one object type in the same photo never inflate n
    obj_ids = [f'{img}::{obj}' for img, obj in zip(rows['image'], rows['object'])]
    return pd.DataFrame(dict(source='everyday', part=part, obj_id=obj_ids,
                             category=rows['object'].to_numpy(), y_unsafe=y_unsafe, p_unsafe=p_unsafe))


def evaluate_gate(df: pd.DataFrame, safe_pass_max: float, danger_min: float = 0.60) -> dict:
    """Measure object-level and image-level false-safe miss rates & safe-clearance rates."""
    if not len(df):
        return {}
    p = df['p_unsafe'].to_numpy(float)
    y = df['y_unsafe'].to_numpy(bool)
    cleared_safe = p < safe_pass_max
    called_danger = p >= danger_min

    # Object-level miss: an unsafe physical object is missed if ANY of its views is wrongly cleared as safe
    unsafe_df = df[df['y_unsafe']]
    n_unsafe_obj = int(unsafe_df['obj_id'].nunique())
    if n_unsafe_obj:
        obj_min_p = unsafe_df.groupby('obj_id')['p_unsafe'].min().to_numpy(float)
        obj_miss_rate = float(np.mean(obj_min_p < safe_pass_max))
    else:
        obj_miss_rate = 0.0

    safe_df = df[~df['y_unsafe']]
    n_safe_obj = int(safe_df['obj_id'].nunique())
    safe_clear_img = float(np.mean(cleared_safe[~y])) if (~y).any() else 0.0
    uncertain_rate = float(np.mean((~cleared_safe) & (~called_danger)))
    return dict(
        safe_pass_max=round(float(safe_pass_max), 5),
        n_images=int(len(df)),
        n_unsafe_objects=n_unsafe_obj,
        n_safe_objects=n_safe_obj,
        unsafe_miss_rate_image=round(float(np.mean(cleared_safe[y])) if y.any() else 0.0, 4),
        unsafe_miss_rate_object=round(obj_miss_rate, 4),
        safe_cleared_rate_image=round(safe_clear_img, 4),
        uncertain_abstain_rate=round(uncertain_rate, 4),
    )


def fit_and_compare(cal_df: pd.DataFrame, eval_dfs: dict[str, pd.DataFrame],
                    *, alpha: float = 0.05, delta: float = 0.05, danger_min: float = 0.60) -> tuple[ObjectConformalGate, dict]:
    """Fit split & PAC object-level gates vs naive image-level gate on `cal_df` and score on `eval_dfs`."""
    # 1) Naive image-level conformal (treats every row as an independent object)
    image_gate = ObjectConformalGate.calibrate(
        cal_df['p_unsafe'], cal_df['y_unsafe'], np.arange(len(cal_df)),
        alpha=alpha, delta=None, danger_min=danger_min,
    )
    # 2) Object-level split conformal
    obj_split = ObjectConformalGate.calibrate(
        cal_df['p_unsafe'], cal_df['y_unsafe'], cal_df['obj_id'],
        alpha=alpha, delta=None, danger_min=danger_min,
    )
    # 3) Object-level PAC conformal (finite-sample 1 - delta confidence guarantee)
    obj_pac = ObjectConformalGate.calibrate(
        cal_df['p_unsafe'], cal_df['y_unsafe'], cal_df['obj_id'],
        alpha=alpha, delta=delta, danger_min=danger_min,
    )

    methods = {
        'fixed_0.30_safe_max': 0.30,
        f'image_conformal_a{alpha}': image_gate.safe_pass_max,
        f'object_split_conformal_a{alpha}': obj_split.safe_pass_max,
        f'object_pac_conformal_a{alpha}_d{delta}': obj_pac.safe_pass_max,
    }
    results = {}
    for split_name, df in eval_dfs.items():
        results[split_name] = {m: evaluate_gate(df, thr, danger_min=danger_min) for m, thr in methods.items()}
    summary = dict(
        alpha=alpha,
        delta=delta,
        calibration_images=int(len(cal_df)),
        calibration_unsafe_objects=obj_pac.n_unsafe_objects,
        gates=dict(
            image_conformal=image_gate.to_json(),
            object_split=obj_split.to_json(),
            object_pac=obj_pac.to_json(),
        ),
        evaluations=results,
    )
    return obj_pac, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--ckpt', type=Path, required=True)
    ap.add_argument('--alpha', type=float, default=0.05)
    ap.add_argument('--delta', type=float, default=0.05)
    ap.add_argument('--danger-min', type=float, default=0.60)
    ap.add_argument('--fit', action='store_true', help='fit & save conformal_gate.json next to --ckpt using dev/val only')
    ap.add_argument('--final', action='store_true', help='evaluate once on held-out test, coco, and ChildSUn test')
    ap.add_argument('--out', type=Path, help='optional report output directory (default: checkpoint folder)')
    args = ap.parse_args()

    clf = ObjectClassifier(str(args.ckpt), names=False)
    cal_parts = [predict_everyday(clf, 'dev')]
    if Path(load_config()['paths']['raw_data']).exists():
        cal_parts.append(predict_childsun(clf, 'val'))
    cal_df = pd.concat([d for d in cal_parts if len(d)], ignore_index=True)

    eval_dfs = {'calibration_dev_val': cal_df}
    if args.final:
        eval_dfs['everyday_test'] = predict_everyday(clf, 'test')
        eval_dfs['coco_val2017'] = predict_everyday(clf, 'coco')
        if Path(load_config()['paths']['raw_data']).exists():
            eval_dfs['childsun_test'] = predict_childsun(clf, 'test')

    pac_gate, summary = fit_and_compare(cal_df, eval_dfs, alpha=args.alpha, delta=args.delta, danger_min=args.danger_min)
    out_dir = args.out or args.ckpt.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.fit:
        pac_gate.save(args.ckpt.with_name('conformal_gate.json'))
        print(f'Saved PAC conformal gate to {args.ckpt.with_name("conformal_gate.json")}: safe_pass_max={pac_gate.safe_pass_max}')
    rep_name = 'conformal_final.json' if args.final else 'conformal_dev.json'
    (out_dir / rep_name).write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary['evaluations'], indent=2))


if __name__ == '__main__':
    main()
