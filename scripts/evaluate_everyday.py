"""How often are knives, forks and scissors in everyday photos recognised as dangerous?

    python scripts/evaluate_everyday.py                      # development part: for choices, as often as you like
    python scripts/evaluate_everyday.py --fit                # also fit the joint confidence (vision/second_opinion.py)
    python scripts/evaluate_everyday.py --final              # the scored parts old, test and coco: once, at the end

Two questions, for each network in --net name=checkpoint:
  boxes     the object is already boxed (by a person). Does the network call it dangerous?
  pictures  whole pictures: does YOLO find it and does YOLO or the network call it dangerous? With false boxes counted.
Ranges are 95% over photographers (Open Images) or pictures (COCO, which does not name them).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from childsafe.classifier.calibration import softmax
from childsafe.config import EVERYDAY_CHECKPOINTS, MOBILENET_CHECKPOINT, load_config
from childsafe.data.everyday import EverydayCrops, in_context, square
from childsafe.vision.detection import LABEL_ALIASES
from childsafe.vision.object_classifier import ObjectClassifier
from childsafe.vision.second_opinion import distinct, joint_confidence, _logit

SHARP = ('fork', 'knife', 'scissors')
ASKED = SHARP + ('pen',)                       # names the second opinion can give; YOLO calls many pens toothbrushes
DANGEROUS = SHARP + ('pen', 'coin', 'heater', 'socket')
DATA, OUT = ROOT / 'data/external/everyday', ROOT / 'outputs/everyday'


class Prepared(EverydayCrops):
    """Each crop prepared the way each checkpoint wants it."""
    def __init__(self, rows, folder, nets):
        super().__init__(rows.assign(object='x'), folder, ['x'])
        self.styles = [(c.tf, c.context) for c in nets.values()]

    def __getitem__(self, i):
        crop, (x0, y0, x1, y1) = self.crop(i), (int(round(v)) for v in self.boxes[i])
        x0, y0, x1, y1 = max(0, x0), max(0, y0), max(x1, x0 + 4), max(y1, y0 + 4)
        return [tf(Image.fromarray(in_context(crop, (x0, y0, x1, y1)) if around else square(crop[y0:y1, x0:x1]))) for tf, around in self.styles]


@torch.no_grad()
def ask(nets, rows, folder, title):
    """{net: (calibrated class probabilities, features)} for every row; the pictures are read once for all networks and the
    answers kept in outputs/everyday/answers."""
    file = lambda clf: OUT / 'answers' / f'{title}_{len(rows)}_{clf.checksum[:16]}.npz'
    kept = {n: tuple(np.load(file(c)).values()) for n, c in nets.items() if file(c).exists()}
    nets = {n: c for n, c in nets.items() if n not in kept}
    if not nets:
        return kept
    parts = {n: ([], []) for n in nets}
    for xs in DataLoader(Prepared(rows, folder, nets), 128, num_workers=2 if len(rows) > 2000 else 0):
        for (name, clf), x in zip(nets.items(), xs):
            for kept_here, values in zip(parts[name], clf.forward(x)):
                kept_here.append(values)
    (OUT / 'answers').mkdir(parents=True, exist_ok=True)
    for n, (a, b) in parts.items():
        kept[n] = softmax(np.concatenate(a), nets[n].temperature), np.concatenate(b).astype(np.float16)
        np.savez(file(nets[n]), p=kept[n][0], f=kept[n][1])
    return kept


def remember(clf, p, features, memory):
    """The answers, blended with an object memory as in the app when there is one."""
    if memory is None:
        return p, list(clf.classes), clf.unsafe, clf.unknown
    from childsafe.classifier.memory import blend, join_classes
    names, unsafe, unknown, index = join_classes(clf.classes, clf.unsafe, clf.unknown, memory)
    keep = [i for i, n in enumerate(clf.classes) if n in ('fruit', 'food') and n not in memory.names]
    p, _ = blend(p, memory.similarity(features), memory, index, len(names), keep, .8)
    return p, list(names), unsafe, unknown


def called(p, unsafe, unknown, group, threshold=.7):
    """The app's reading. group: all dangerous names together decide (since 23/12/2026), before that the best name had to."""
    danger = p[:, unsafe].sum(1)
    known = (p[:, unknown].sum(1) < .5) & ~unknown[p.argmax(1)]
    sure = known if group else known & (p.max(1) >= threshold)
    return sure & (danger >= threshold), known & (p.max(1) >= threshold) & (danger <= 1 - threshold)


def ranged(values, who, seed=0):
    names, index = np.unique(np.asarray(who).astype(str), return_inverse=True)
    if not len(names):
        return None
    total, n = np.bincount(index, np.asarray(values, float)), np.bincount(index)
    draw = np.random.default_rng(seed).integers(0, len(names), (3000, len(names)))
    low, high = np.quantile(total[draw].sum(1) / n[draw].sum(1), (.025, .975))
    return dict(value=round(float(np.mean(values)), 4), low=round(float(low), 4), high=round(float(high), 4), n=len(index))


def overlap(g, d):
    x0, y0 = np.maximum(g[0], d[:, 0]), np.maximum(g[1], d[:, 1])
    x1, y1 = np.minimum(g[2], d[:, 2]), np.minimum(g[3], d[:, 3])
    both = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    return both / ((g[2] - g[0]) * (g[3] - g[1]) + (d[:, 2] - d[:, 0]) * (d[:, 3] - d[:, 1]) - both)


def yolo(part, weights):
    """YOLO's boxes from confidence 0.05 on the pictures with cutlery, scissors, pens or coins and up to 700 others."""
    import cv2
    folder = OUT / f'yolo_{Path(weights).stem}_{part}'
    if not (folder / 'found.pkl').exists():
        from concurrent.futures import ProcessPoolExecutor
        from ultralytics import YOLO
        from pack_everyday_crops import cut
        folder.mkdir(parents=True, exist_ok=True)
        b = pd.read_csv(DATA / 'boxes.csv')
        b = b[b.part == part]
        first = b[b.object.isin(SHARP + ('spoon', 'pen', 'coin'))].image.unique()
        images = list(first) + list(np.random.default_rng(0).permutation(np.setdiff1d(b.image.unique(), first))[:700])
        model, rows = YOLO(weights), []
        for name in images:
            picture = cv2.imdecode(np.fromfile(DATA / 'pictures' / f'{name}.jpg', np.uint8), 1)
            h, w = picture.shape[:2]
            r = model.predict(picture, conf=.05, verbose=False, device=0 if torch.cuda.is_available() else 'cpu')[0].boxes
            for x, c, s in zip(r.xyxyn.cpu().numpy(), r.cls.cpu().numpy(), r.conf.cpu().numpy()):
                rows.append((name, model.names[int(c)], float(s), *x))
        found = pd.DataFrame(rows, columns='image label conf x0 y0 x1 y1'.split())
        found = found[found.label != 'person'].reset_index(drop=True)
        packed, at = [], 0
        jobs = [(n, list(g[['x0', 'y0', 'x1', 'y1']].itertuples(name=None))) for n, g in found.groupby('image', sort=False)]
        with ProcessPoolExecutor(5) as pool, open(folder / 'crops.bin', 'wb') as f:
            for cuts in pool.map(cut, jobs, chunksize=16):
                for i, data, *place in cuts:
                    f.write(data)
                    packed.append((i, at, len(data), *place))
                    at += len(data)
        found = found.join(pd.DataFrame(packed, columns='row at size bx0 by0 bx1 by1 pixels'.split()).set_index('row'), how='inner')
        pd.Series(images).to_pickle(folder / 'pictures.pkl')
        found.reset_index(drop=True).to_pickle(folder / 'found.pkl')
    found = pd.read_pickle(folder / 'found.pkl')
    return found.assign(label=found.label.replace(LABEL_ALIASES)), list(pd.read_pickle(folder / 'pictures.pkl')), folder


def without_danger(images):
    danger = set(pd.read_csv(DATA / 'pictures_with_danger.csv').image)
    return {i for i in images if i.startswith('coco_') and i not in danger}


def match(found, boxes):
    """For each labelled sharp object the YOLO boxes on it (overlap from 0.5); and which boxes lie in a picture that is
    known to hold nothing dangerous (COCO only: Open Images does not label every knife)."""
    groups = {k: v for k, v in found.groupby('image')}
    pairs = []
    for row in boxes[boxes.object.isin(ASKED)].itertuples():
        d = groups.get(row.image)
        if d is not None:
            o = overlap((row.x0, row.y0, row.x1, row.y1), d[['x0', 'y0', 'x1', 'y1']].to_numpy())
            pairs += [(row.Index, i) for i in d.index[o >= .5]]
    return pd.DataFrame(pairs, columns=['object', 'box']), found.image.isin(without_danger(boxes.image)).to_numpy()


def fit(found, pairs, clean, p_sharp, asked):
    """Logistic regression: is there a sharp object in this box? YOLO's boxes on labelled sharp objects against the boxes
    in pictures without anything dangerous (elsewhere an unlabelled knife would count as a mistake). Only boxes the app
    would ask about."""
    yes = found.index.isin(pairs.box)
    use = (yes | clean) & asked
    x = np.stack([np.ones(len(found)), _logit(found.conf), found.label.isin(ASKED).astype(float), _logit(p_sharp)], 1)[use]
    y, w = yes[use].astype(float), np.zeros(4)
    for _ in range(60):                                   # Newton steps with a little shrinkage
        q = 1 / (1 + np.exp(-x @ w))
        w = w + np.linalg.solve((x * (q * (1 - q))[:, None]).T @ x + np.eye(4), x.T @ (y - q) - w)
    return [round(float(v), 4) for v in w]


@torch.no_grad()
def childsun(nets, part):
    """ChildSUn's leak-free split: right names (a fruit called food counts as right), dangerous things called dangerous,
    and harmless ones called dangerous. Best name without a threshold, as in docs/results_moduleA.md."""
    cfg = load_config()
    rows = pd.read_csv(cfg['paths']['splits'])
    rows, out = rows[rows.split_group == part], {}
    images = [Image.open(Path(cfg['paths']['raw_data']) / p).convert('RGB') for p in rows.path]
    truth, bad, who = rows.category.to_numpy(), (rows.label == 'unsafe').to_numpy(), rows.group.to_numpy()
    for name, clf in nets.items():
        p = np.concatenate([softmax(clf.forward(torch.stack([clf.tf(i) for i in images[at:at + 64]]))[0], clf.temperature) for at in range(0, len(images), 64)])
        best = np.array(clf.classes)[p.argmax(1)]
        danger = clf.unsafe[p.argmax(1)]
        out[f'ChildSUn {part} | {name}'] = dict(right_name=ranged((best == truth) | (best == 'food') & (truth == 'fruit'), who),
                                               dangerous_called_dangerous=ranged(danger[bad], who[bad]),
                                               harmless_called_dangerous=ranged(danger[~bad], who[~bad]))
    return out


def versions(net, memories):
    return [(net, None)] + ([(net + ' + memory', memories[net])] if net in memories else [])


def publish(checkpoint, target, detector, fitted):
    """Make a network live, with what was fitted for it and this detector (kept next to that for other detectors)."""
    new, before = torch.load(checkpoint, map_location='cpu', weights_only=False), {}
    if target.exists():
        live = torch.load(target, map_location='cpu', weights_only=False)
        if live['state_dict'].keys() == new['state_dict'].keys() and all(torch.equal(v, live['state_dict'][k]) for k, v in new['state_dict'].items()):
            before = live.get('second_opinion') or {}
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save(new | {'second_opinion': before | {detector: fitted}}, target)
    print('live network:', target, 'with', detector)


def whole_pictures(args, cfg, part, weights, nets, memories, boxes, paths):
    """What YOLO finds in whole pictures, alone and with each network's second opinion, and how many false boxes."""
    found, pictures, folder = yolo(part, weights)
    here = boxes[(boxes.part == part) & boxes.image.isin(pictures)]
    pairs, clean = match(found, here)
    quiet, report, at = len(without_danger(set(pictures))), {}, f'{part} | {Path(weights).stem}'

    def score(keep):
        out = dict(false_per_100_pictures=round(100 * float((keep & clean).sum()) / quiet, 2) if quiet else None)
        for title, kinds in (('sharp', SHARP), ('pen', ('pen',))):
            these = here[here.object.isin(kinds)]
            hit = these.index.isin(pairs.object[pairs.box.isin(found.index[keep])])
            out[title + '_found'] = ranged(hit, these.author.fillna(these.image))
        return out
    single = np.zeros(len(found), bool)                    # the app's merging of weak boxes on one object
    asked = (found.conf >= .35) | (found.conf >= args.from_conf) & found.label.isin(ASKED + ('spoon',))
    for _, g in found[asked].groupby('image'):
        single[g.index[distinct(g[['x0', 'y0', 'x1', 'y1']].to_numpy(), list(g.label), list(g.conf), ASKED)]] = True
    name_sharp, conf = found.label.isin(ASKED).to_numpy(), found.conf.to_numpy()
    for start in (.1, .35, .6):
        report[f'{at} alone from {start}'] = score(name_sharp & (conf >= start))
    answers = ask(nets, found, folder, folder.name)
    for net, clf in nets.items():
        for title, memory in versions(net, memories):
            q, classes, unsafe, unknown = remember(clf, *answers[net], memory)
            p_sharp = q[:, [c in ASKED for c in classes]].sum(1)
            danger, _ = called(q, unsafe, unknown, False)
            report[f'{at} or {title}, from .35, best name rule (the app before 23/12/2026)'] = score((conf >= .35) & (name_sharp | danger))
            fitted, least = (clf.second_opinion or {}).get(Path(weights).name), cfg['detector']['second_opinion']['min_joint']
            if args.fit:
                w = fit(found, pairs, clean, p_sharp, single)
                joint = joint_confidence(conf, name_sharp, p_sharp, w)
                # As sure as YOLO alone at 0.35: from here on no more false boxes than it gives there.
                alone, wrong = (name_sharp & (conf >= .35) & clean).sum(), np.sort(joint[single & clean & (name_sharp | (conf < .6))])[::-1]
                fitted = dict(weights=w, sure_joint=round(float(wrong[min(alone, len(wrong) - 1)]) + 5e-4, 3))
                print(at, title, fitted, flush=True)
                machine, _, chosen = (args.publish or '').partition('=')
                if title == chosen:
                    publish(paths[net], EVERYDAY_CHECKPOINTS[machine], Path(weights).name, fitted)
            if fitted:
                joint = joint_confidence(conf, name_sharp, p_sharp, fitted['weights'])
                allowed = single & (name_sharp | (conf < .6))                     # what YOLO is sure of keeps its name
                for low, start, word in ((least, .35, 'possible'), (fitted['sure_joint'], .6, 'certain')):
                    report[f'{at} with second opinion of {title}, {word}'] = score(allowed & (joint >= low) | (name_sharp & (conf >= start)))
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--net', action='append', default=[], help='name=checkpoint; default: the old and the new live network')
    ap.add_argument('--memory', action='append', default=[], help='object memory file; used with the network it was built for')
    ap.add_argument('--final', action='store_true', help='score on the parts kept for the end')
    ap.add_argument('--fit', action='store_true')
    ap.add_argument('--publish', help='gpu=NAME or any=NAME: make this network live on NVIDIA machines or on the others (needs --fit)')
    ap.add_argument('--yolo', action='append', default=[], help='detector weights; default: the ones for an NVIDIA GPU')
    ap.add_argument('--from-conf', type=float, help='weakest YOLO box to ask about; default: the setting of the app')
    ap.add_argument('--skip', action='append', default=[], help='network@detector pairs to leave out, e.g. before@yolo11m-seg')
    ap.add_argument('--skip-pictures', action='store_true')
    args = ap.parse_args()
    if args.final and (OUT / 'final.json').exists():
        raise SystemExit(f"{OUT / 'final.json'} exists: these parts have been scored. Choosing again after seeing them would make the numbers worthless.")
    cfg = load_config()
    args.from_conf = args.from_conf or cfg['detector']['second_opinion']['from_conf']
    args.yolo = args.yolo or [cfg['detector']['weights_gpu']]
    paths = dict(n.split('=', 1) for n in args.net) or {'before': str(MOBILENET_CHECKPOINT)}
    nets, memories = {n: ObjectClassifier(p) for n, p in paths.items()}, {}
    from childsafe.classifier.memory import ObjectMemory
    for file in args.memory:
        memory = ObjectMemory.load(file)
        memories.update({n: memory for n, c in nets.items() if c.checksum == memory.checkpoint})
    boxes = pd.read_csv(DATA / 'boxes.csv')
    # Networks that want to see the surroundings need the wider crops; the older ones do better on the sharper tight ones.
    wide = DATA / 'around' if (DATA / 'around/crops.csv').exists() else DATA
    folders = {n: wide if c.context else DATA for n, c in nets.items()}
    crops = {f: pd.read_csv(f / 'crops.csv') for f in set(folders.values())}
    report = childsun(nets, 'test' if args.final else 'val')
    for part in ('old', 'test', 'coco') if args.final else ('dev',):
        for net, clf in nets.items():
            rows = crops[folders[net]]
            rows = rows[rows.part == part]
            if not len(rows):
                continue
            names, who = rows.object.to_numpy(), rows.author.fillna(rows.image).to_numpy()
            sharp, harmless, cutlery = np.isin(names, SHARP), ~np.isin(names, DANGEROUS), np.isin(names, SHARP + ('spoon',))
            answers = ask({net: clf}, rows, folders[net], part)
            for title, memory in versions(net, memories):
                p, classes, unsafe, unknown = remember(clf, *answers[net], memory)
                right = np.array(classes)[p.argmax(1)] == names
                for group in (False, True):
                    danger, safe = called(p, unsafe, unknown, group)
                    report[f'{part} | {title} | {"group rule" if group else "best name rule"}'] = dict(
                        sharp_called_dangerous=ranged(danger[sharp], who[sharp]), sharp_called_harmless=ranged(safe[sharp], who[sharp]),
                        harmless_called_dangerous=ranged(danger[harmless], who[harmless]),
                        **{f'{k}_called_dangerous': round(float(danger[names == k].mean()), 3) for k in DANGEROUS if (names == k).any()},
                        right_name=ranged(right[cutlery], who[cutlery]))
        for weights in [] if args.skip_pictures or part == 'old' else args.yolo:
            some = {n: c for n, c in nets.items() if f'{n}@{Path(weights).stem}' not in args.skip}
            report |= whole_pictures(args, cfg, part, weights, some, memories, boxes, paths)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ('final.json' if args.final else 'dev.json')).write_text(json.dumps(dict(nets=paths, yolo=args.yolo, report=report), indent=1))
    show = lambda v: f"{100 * v['value']:.1f} [{100 * v['low']:.0f}-{100 * v['high']:.0f}]" if isinstance(v, dict) else v
    for k, r in report.items():
        print(k, '::', ', '.join(f'{a} {show(b)}' for a, b in r.items() if b is not None))


if __name__ == '__main__':
    main()
