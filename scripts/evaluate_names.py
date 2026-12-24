"""How often is the finer name (vision/many_names.py) right, and is soft food told from dangerous things?

    python scripts/evaluate_names.py --checkpoint outputs/everyday/live_gpu/best.pt --detector models/yolo11m-seg.pt --fit
    python scripts/evaluate_names.py --checkpoint ... --detector ... --part test

--fit chooses the weight of the network's score and of YOLO's name on the dev part (scored by 5-fold cross-validation over
pictures, so no picture is judged with weights it helped to choose) and stores them in names.pt. The other parts are for
one final score with the stored weights. Every labelled object counts once, cut out by its labelled box: finding the object
is not measured here.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from childsafe.classifier.models import load_checkpoint
from childsafe.config import load_config
from childsafe.data.name_map import alike, ours
from childsafe.evaluation.sessions import file_hash
from childsafe.vision.many_names import FOOD_GROUP, HAZARD_GROUPS, evidence
from childsafe.vision.name_branch import load_names, trunk
from childsafe.vision.tracking import iou
from childsafe.vision.vocabulary import COCO_SPELLING, read
from train_everyday import to_gpu
from train_names import DATA, Crops, batches


def objects(part):
    """Labelled objects of a part with their crop and their box in the picture (fractions)."""
    crops, boxes = (pd.read_csv(DATA / f) for f in ('crops.csv', 'boxes.csv'))
    keys = ['image', 'name', 'author', 'n']
    for d in (crops, boxes):
        d['author'] = d.author.fillna('').astype(str)
        d['n'] = d.groupby(['part', 'image', 'name', 'author']).cumcount()
    out = crops[crops.part == part].merge(boxes[boxes.part == part][keys + ['x0', 'y0', 'x1', 'y1']], on=keys)
    return out.assign(c=out.name.map(ours)).dropna(subset='c').reset_index(drop=True)


def yolo_names(rows, weights, size=640):
    """YOLO's (name, score) for each object: its most confident box on the same place, or None."""
    from ultralytics import YOLO
    model, out = YOLO(weights), [None] * len(rows)
    groups = list(rows.groupby('image'))
    for start in range(0, len(groups), 16):
        part = groups[start:start + 16]
        pictures = [cv2.imread(str(DATA / 'pictures' / f'{image}.jpg')) for image, _ in part]
        for (_, g), r in zip(part, model.predict(pictures, conf=.1, imgsz=size, verbose=False)):
            found = [(tuple(b), r.names[int(c)], float(s)) for b, c, s in
                     zip(r.boxes.xyxyn.cpu().numpy(), r.boxes.cls, r.boxes.conf)]
            for x in g.itertuples():
                here = [(s, n) for b, n, s in found if iou(b, (x.x0, x.y0, x.x1, x.y1)) >= .5]
                if here:
                    s, n = max(here)
                    out[x.Index] = COCO_SPELLING.get(n, n), s
    return out


def mixed(own, yolo, weights):
    return (weights[0] * own + weights[1] * yolo).log_softmax(1)


def fit(own, yolo, truth):
    w = torch.tensor([1., .7], device=own.device, requires_grad=True)
    opt = torch.optim.Adam([w], lr=.05)
    for _ in range(150):
        loss = F.cross_entropy(mixed(own, yolo, w), truth)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return [round(v, 3) for v in w.tolist()]


def report(title, p, truth, near):
    best, i = p.max(1)
    right, close = (i == truth).float(), near[torch.arange(len(i)), i].float()
    parts = [f'{title}: right {right.mean():.1%}, right or near {close.mean():.1%}']
    for u in (.5, .7):
        g = best >= u
        parts.append(f'shown from {u}: {g.float().mean():.0%} of objects, right {right[g].mean():.0%}, right or near {close[g].mean():.0%}')
    print(' | '.join(parts))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--checkpoint', type=Path, required=True)
    ap.add_argument('--detector', required=True)
    ap.add_argument('--part', default='dev')
    ap.add_argument('--fit', action='store_true')
    a = ap.parse_args()
    if a.fit and a.part != 'dev':
        ap.error('weights are chosen on the dev part only')
    model, ck = load_checkpoint(str(a.checkpoint), 'cuda')
    model.eval()
    file = a.checkpoint.with_name('names.pt')
    info, branch = load_names(file, model, ck['arch'], file_hash(a.checkpoint), 'cuda')
    place, rows = {n: i for i, n in enumerate(info.names)}, objects(a.part)
    own = []
    with torch.inference_mode(), torch.autocast('cuda', torch.float16):
        for _, x in batches(Crops(DATA, rows), np.arange(len(rows)), 64):
            own.append(branch(trunk(model, ck['arch'], to_gpu(x, 'cuda'))).float())
    seen = torch.tensor(info.seen).cuda()
    own = torch.cat(own).masked_fill(~seen, -1e4).log_softmax(1).clone()
    yolo = torch.zeros_like(own)
    for i, answer in enumerate(yolo_names(rows, a.detector)):
        if answer and answer[0] in place and info.seen[place[answer[0]]]:
            yolo[i, place[answer[0]]] = evidence(answer[1])
    truth = torch.tensor([place[n] for n in rows.c]).cuda()
    near = torch.tensor([[alike(c, n) for n in info.names] for c in rows.c.unique()]).cuda()[
        torch.tensor(pd.factorize(rows.c)[0]).cuda()]
    detector = Path(a.detector).name
    if a.fit:
        code = pd.factorize(rows.image)[0]
        fold = torch.tensor(np.random.default_rng(0).permutation(code.max() + 1)[code] % 5).cuda()
        p = torch.zeros_like(own)
        for k in range(5):
            p[fold == k] = mixed(own[fold == k], yolo[fold == k], fit(own[fold != k], yolo[fold != k], truth[fold != k])).exp()
        weights = fit(own, yolo, truth)
        saved = torch.load(file, map_location='cpu', weights_only=True)
        saved.setdefault('mix', {})[detector] = weights
        torch.save(saved, file)
    else:
        weights = info.weights[detector]
        p = mixed(own, yolo, weights).exp()
    print(f'{a.part}: {len(rows)} objects, {rows.c.nunique()} names, {rows.image.nunique()} pictures; {detector} named '
          f'{(yolo.sum(1) > 0).float().mean():.0%}; weights {weights}')
    report('YOLO alone', torch.where(yolo.sum(1, keepdim=True) > 0, (yolo > 0).float(), torch.zeros_like(yolo)), truth, near)
    report('network alone', own.exp(), truth, near)
    report('both', p, truth, near)
    settings, words = load_config()['many_names'], read()
    group = [words[n][1] for n in info.names]
    hard = set(settings['hard_food'])
    soft = torch.tensor([g == FOOD_GROUP and n not in hard for g, n in zip(group, info.names)]).cuda()
    risky = torch.tensor([g in HAZARD_GROUPS or n in hard for g, n in zip(group, info.names)]).cuda()
    is_soft, is_risky, u, v = soft[truth], risky[truth], settings['food_from'], settings['hazard_from']
    as_food, as_risky = p[:, soft].sum(1) >= u, p[:, risky].sum(1) >= v
    print(f'soft food taken for food: {as_food[is_soft].float().mean():.1%} of {int(is_soft.sum())}; dangerous things taken for food: '
          f'{int(as_food[is_risky].sum())} of {int(is_risky.sum())}; anything else: {as_food[~is_soft & ~is_risky].float().mean():.1%}')
    print(f'dangerous things known as such: {as_risky[is_risky].float().mean():.1%}; anything else taken for dangerous: '
          f'{as_risky[~is_risky].float().mean():.1%} of {int((~is_risky).sum())}')


if __name__ == '__main__':
    main()
