"""Train the object classifier on ChildSUn plus everyday crops, for objects as a webcam sees them.

    python scripts/build_everyday_set.py --plan --download
    python scripts/pack_everyday_crops.py
    python scripts/train_everyday.py --arch mobilenetv3_large_100

ChildSUn keeps its leak-free group split. The epoch is chosen on the development part and ChildSUn's validation part;
the `old`, `test` and `coco` parts and ChildSUn's test part are not read here (scripts/evaluate_everyday.py does that).
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from childsafe.classifier.calibration import fit_temperature, softmax
from childsafe.classifier.models import create_model, load_checkpoint, save_checkpoint
from childsafe.config import load_config
from childsafe.data.dataset import MEAN, STD
from childsafe.data.everyday import EverydayCrops, WholePictures, webcam_batch

UNSAFE = ('coin', 'fork', 'heater', 'knife', 'pen', 'scissors', 'socket')
SHARP = ('fork', 'knife', 'scissors')


def to_gpu(x, device, spoil=False):
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in (MEAN, STD))
    x = x.to(device, non_blocking=True).float() / 255
    return ((webcam_batch(x) if spoil else x) - mean) / std


@torch.no_grad()
def scores(model, loader, device):
    model.eval()
    out, y = [], []
    for x, t in loader:
        with torch.autocast(device.type, enabled=device.type == 'cuda'):
            out.append(model(to_gpu(x, device)).float().cpu())
        y.append(t)
    return torch.cat(out).numpy(), torch.cat(y).numpy()


def summary(logits, y, classes, temperature=1., threshold=.7):
    """The app's reading: an answer counts only from `threshold`; danger is the total of the dangerous classes."""
    p = softmax(logits, temperature)
    unsafe = np.array([c in UNSAFE for c in classes])
    danger, other = p[:, unsafe].sum(1), p[:, classes.index('other')]
    called = (p.max(1) >= threshold) & (danger >= threshold) & (other < .5)
    names = np.array(classes)[y]
    sharp, harmless = np.isin(names, SHARP), ~np.isin(names, UNSAFE)
    right = p.argmax(1) == y
    f1 = []
    for c in np.unique(y):
        hit = (right & (y == c)).sum()
        f1.append(2 * hit / max(1, (y == c).sum() + (p.argmax(1) == c).sum()))
    return dict(accuracy=right.mean(), macro_f1=np.mean(f1), danger_recall=called[~harmless].mean(),
                sharp_recall=called[sharp].mean() if sharp.any() else np.nan, false_danger=called[harmless].mean(),
                sharp_recall_group=(danger >= threshold)[sharp].mean() if sharp.any() else np.nan,
                false_danger_group=(danger >= threshold)[harmless].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--arch', default='mobilenetv3_large_100')
    ap.add_argument('--epochs', type=int, default=12)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=5e-4)
    ap.add_argument('--per-epoch', type=int, default=40000)
    ap.add_argument('--childsun-share', type=float, default=.15)
    ap.add_argument('--danger-weight', type=float, default=.5, help='weight of the dangerous-or-not loss')
    ap.add_argument('--start', help='checkpoint to start from (same --arch); its last layer is not used')
    ap.add_argument('--teacher', help='checkpoint of a larger network trained by this script; it answers for the same picture')
    ap.add_argument('--teacher-weight', type=float, default=.7)
    ap.add_argument('--data', type=Path, default=ROOT / 'data/external/everyday')
    ap.add_argument('--context', action='store_true', help='show what is around the box, darker (needs pack_everyday_crops.py crops)')
    ap.add_argument('--childsun', type=Path)
    ap.add_argument('--splits', type=Path)
    ap.add_argument('--workers', type=int, default=5)
    ap.add_argument('--minutes', type=float, default=600)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out')
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = True
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    from childsafe.runtime.resources import prefer_speed
    prefer_speed()

    crops = pd.read_csv(args.data / 'crops.csv')
    split = pd.read_csv(args.splits or load_config()['paths']['splits'])
    childsun = args.childsun or Path(load_config()['paths']['raw_data'])
    classes = sorted(set(crops.object[crops.part == 'train']) | set(split.category))
    number = {c: i for i, c in enumerate(classes)}
    binary = {c: 'unsafe' if c in UNSAFE else 'safe' for c in classes}
    old = lambda part, train: WholePictures([childsun / p for p in split.path[split.split_group == part]],
                                            split.category[split.split_group == part].map(number).to_numpy(), train=train)
    everyday = lambda part, train: EverydayCrops(crops[crops.part == part], args.data, classes, train=train, context=args.context)
    train = [everyday('train', True), old('train', True)]
    # Rarer classes more often (inverse square root), ChildSUn a fixed share of each epoch.
    weights = [torch.from_numpy(np.bincount(d.targets, minlength=len(classes))[d.targets] ** -.5) for d in train]
    weights = torch.cat([w / w.sum() * share for w, share in zip(weights, (1 - args.childsun_share, args.childsun_share))])
    sampler = WeightedRandomSampler(weights, args.per_epoch, replacement=True)
    loader = DataLoader(ConcatDataset(train), args.batch, sampler=sampler, num_workers=args.workers, pin_memory=True,
                        persistent_workers=True, drop_last=True)
    aside = 2 if args.workers > 2 else 0                 # each extra process takes about 1.5 GB of memory
    check = [DataLoader(d, 128, num_workers=aside, persistent_workers=bool(aside)) for d in (everyday('dev', False), old('val', False))]

    out = Path(args.out or ROOT / 'outputs/everyday' / args.arch)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'settings.json').write_text(json.dumps({**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, 'classes': classes, 'crops': len(train[0])}, indent=1))
    model = create_model(args.arch, len(classes), pretrained=not args.start).to(device)
    if args.start:
        state = torch.load(args.start, map_location=device, weights_only=False)['state_dict']
        own = model.state_dict()
        print(model.load_state_dict({k: v for k, v in state.items() if v.shape == own[k].shape}, strict=False), flush=True)
    average = torch.optim.swa_utils.AveragedModel(model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(.998), use_buffers=True)
    decay = [p for p in model.parameters() if p.ndim > 1]
    plain = [p for p in model.parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW([dict(params=decay, weight_decay=.05), dict(params=plain, weight_decay=0)], lr=args.lr)
    steps = args.epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, args.lr, steps, pct_start=.08)
    scaler = torch.amp.GradScaler(enabled=device.type == 'cuda')
    unsafe = torch.tensor([c in UNSAFE for c in classes], device=device)

    teacher = None
    if args.teacher:
        teacher, known = load_checkpoint(args.teacher, device)
        assert known['classes'] == classes, 'the teacher must know the same classes'
        teacher.requires_grad_(False)

    best, history, began = -1., [], time.time()
    for epoch in range(args.epochs):
        model.train()
        t, total, n = time.time(), 0., 0
        for x, y in loader:
            x, y = to_gpu(x, device, spoil=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=device.type == 'cuda'):
                logits = model(x)
                with torch.no_grad():
                    answer = teacher(x).float() if teacher else None
            logits = logits.float()
            loss = F.cross_entropy(logits, y, label_smoothing=.05)
            if teacher:
                learn = F.kl_div(F.log_softmax(logits / 2, 1), F.log_softmax(answer / 2, 1), log_target=True, reduction='batchmean') * 4
                loss = (1 - args.teacher_weight) * loss + args.teacher_weight * learn
            # log-odds of "one of the dangerous classes", so knife-or-fork doubt does not hide the danger
            odds = torch.logsumexp(logits[:, unsafe], 1) - torch.logsumexp(logits[:, ~unsafe], 1)
            loss = loss + args.danger_weight * F.binary_cross_entropy_with_logits(odds, unsafe[y].float())
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
            scaler.step(opt)
            scaler.update()
            sched.step()
            average.update_parameters(model)
            total, n = total + loss.item(), n + 1
        a, b = (summary(*scores(average.module, d, device), classes) for d in check)
        row = dict(epoch=epoch, loss=round(total / n, 4), seconds=round(time.time() - t),
                   **{f'dev_{k}': round(float(v), 4) for k, v in a.items()},
                   childsun_accuracy=round(float(b['accuracy']), 4), childsun_f1=round(float(b['macro_f1']), 4),
                   childsun_recall=round(float(b['danger_recall']), 4))
        history.append(row)
        print(json.dumps(row), flush=True)
        value = (2 * row['dev_macro_f1'] + row['childsun_f1']) / 3
        if value > best:
            best = value
            save_checkpoint(out / 'best.pt', average.module, args.arch, classes, binary, 224, preprocessing='context' if args.context else 'letterbox')
        if (time.time() - began) / 60 > args.minutes:
            break
    ck = torch.load(out / 'best.pt', map_location=device, weights_only=False)
    model.load_state_dict(ck['state_dict'])
    pairs = [scores(model, d, device) for d in check]
    temperature = fit_temperature(np.concatenate([p[0] for p in pairs]), np.concatenate([p[1] for p in pairs]))
    save_checkpoint(out / 'best.pt', model, args.arch, classes, binary, 224, temperature=temperature, preprocessing='context' if args.context else 'letterbox')
    final = {name: {k: round(float(v), 4) for k, v in summary(*p, classes, temperature).items()}
             for name, p in zip(('dev', 'childsun_val'), pairs)}
    (out / 'history.json').write_text(json.dumps(dict(history=history, temperature=temperature, final=final), indent=1))
    print('temperature', round(temperature, 3), json.dumps(final), flush=True)


if __name__ == '__main__':
    main()
