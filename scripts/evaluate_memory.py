"""Does the object memory help on real photos? Settings come from half of the photographers, the score from the rest.

    python scripts/evaluate_memory.py
    python scripts/evaluate_memory.py --ckpt outputs/kaggle_v3/childsafe/outputs/runs/efficientnet_b0_group/best.pt

Photos: data/external/openimages/lowspec (images/ and labels.csv with image,label,x0,y0,x1,y1,author,...).
No photographer is on both sides. The report goes to outputs/memory/.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from childsafe.classifier.calibration import softmax
from childsafe.classifier.memory import ObjectMemory, blend, join_classes
from childsafe.config import MOBILENET_CHECKPOINT, ROOT, load_config
from childsafe.data.example_photos import photo_crops
from childsafe.vision.object_classifier import ObjectClassifier

SHARP = ('fork', 'knife', 'scissors')
SHARED = ('fork', 'knife', 'spoon')              # in the photos and in the network's own classes
GRID = dict(sharpness=(4., 8., 16., 32., 64.), like=(.2, .4, .5, .6, .7, .8), gate=(10., 20., 40.),
            max_weight=(.7, .9, .97), center=(True, False))


def read(folder, tf):
    """Every labelled object cut out in two ways: middle of the box (the old way) and whole box, plus mirrored."""
    x, labels, authors = [], [], []
    for whole, rgb, box, label, author in photo_crops(folder):
        whole = tf(whole)
        x.append(torch.stack([tf(Image.fromarray(rgb[box[1]:box[3], box[0]:box[2]])), whole, whole.flip(2)]))
        labels.append(label)
        authors.append(author)
    return torch.stack(x), np.array(labels), np.array(authors)


@torch.no_grad()
def run_network(clf, x):
    parts = [clf.model.forward_head(clf.model.forward_features(b.to(clf.device)), pre_logits=True)
             for b in x.flatten(0, 1).split(64)]
    features = torch.cat(parts)
    logits = clf.model.get_classifier()(features)
    return (softmax(logits.float().cpu().numpy(), clf.temperature).reshape(*x.shape[:2], -1),
            features.float().cpu().numpy().reshape(*x.shape[:2], -1))


def halves(authors, labels, seed=0):
    """Photographers in random order, each to the side that is shorter of the objects they photographed."""
    side, count = {}, [dict.fromkeys(set(labels), 0) for _ in range(2)]
    for a in np.random.default_rng(seed).permutation(np.unique(authors)):
        names = labels[authors == a]
        side[a] = int(sum(count[1][n] for n in names) < sum(count[0][n] for n in names))
        for n in names:
            count[side[a]][n] += 1
    return np.array([side[a] for a in authors])


def pick(rows, labels, authors, per_object, rng):
    """At most per_object examples of each object, photographers in random order."""
    order = {a: i for i, a in enumerate(rng.permutation(np.unique(authors)))}
    rows = sorted(rows, key=lambda i: order[authors[i]])
    kept, out = {}, []
    for i in rows:
        if kept.get(labels[i], 0) < per_object:
            kept[labels[i]] = kept.get(labels[i], 0) + 1
            out.append(i)
    return np.array(out)


def status(p, unsafe, threshold):
    """The app's own reading of the probabilities (alerts/processor.py): unsafe, safe or uncertain."""
    danger = p[:, unsafe].sum(1)
    sure = (p.max(1) >= threshold) & (np.maximum(danger, 1 - danger) >= threshold)
    return sure & (danger >= .5), sure & (danger < .5)


def interval(values, authors, seed=0):
    """95% range over photographers."""
    names, index = np.unique(authors, return_inverse=True)
    total, n = np.bincount(index, values), np.bincount(index)
    draw = np.random.default_rng(seed).integers(0, len(names), (4000, len(names)))
    return np.quantile(total[draw].sum(1) / n[draw].sum(1), (.025, .975)).round(4).tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', type=Path, default=MOBILENET_CHECKPOINT)
    ap.add_argument('--photos', type=Path, default=ROOT / 'data/external/openimages/lowspec')
    args = ap.parse_args()
    clf = ObjectClassifier(str(args.ckpt))
    out = ROOT / 'outputs/memory'
    out.mkdir(parents=True, exist_ok=True)
    checksum = clf.checksum
    cache = out / f'features_{checksum[:12]}.npz'
    if not cache.exists():                           # delete this file after changing the photos or the crop
        x, labels, authors = read(args.photos, clf.tf)
        p, features = run_network(clf, x)
        np.savez(cache, p=p, features=features, labels=labels, authors=authors)
    with np.load(cache) as z:
        p, features, labels, authors = (z[k] for k in ('p', 'features', 'labels', 'authors'))
    cfg = load_config()
    threshold = cfg['calibration']['reject_threshold']
    food_from = cfg['food']['classifier_min_conf']
    food = [i for i, n in enumerate(clf.classes) if n in cfg['food']['classifier_classes']]   # never in these photos
    test = halves(authors, labels) == 1
    dev_rows, test_rows = np.flatnonzero(~test), np.flatnonzero(test)
    danger = {n: n in SHARP for n in set(labels)}
    print(f'{len(labels)} objects, {len(set(authors))} photographers; '
          f'settings from {len(dev_rows)} objects, score on {len(test_rows)}', flush=True)

    def remember(rows, settings):
        return ObjectMemory(features[rows, 1:].reshape(-1, features.shape[-1]), np.repeat(labels[rows], 2),
                            danger, checksum, settings)

    def ask(memory, rows):
        names, unsafe, _, index = join_classes(clf.classes, clf.unsafe, clf.unknown, memory)
        return blend(p[rows, 1], memory.similarity(features[rows, 1]), memory, index, len(names), food, food_from)[0], np.array(names), unsafe

    # ---- settings: 5 groups of development photographers, each scored with examples from the other four.
    # Half of the score is for objects in the memory, half for knives and forks left out of it, so the
    # memory may not overrule the network on objects it has never been shown.
    rng = np.random.default_rng(1)
    folds = {a: i % 5 for i, a in enumerate(rng.permutation(np.unique(authors[dev_rows])))}
    fold = np.array([folds.get(a, -1) for a in authors])
    jobs = {True: [], False: []}
    for k in range(5):
        known = pick([i for i in dev_rows if fold[i] != k], labels, authors, 20, rng)
        asked = np.flatnonzero(fold == k)
        parts = [(known, asked, 0)] + [(known[labels[known] != n], asked[labels[asked] == n], 1)
                                       for n in ('knife', 'fork') if (labels[asked] == n).any()]
        for center, (known_part, asked_part, kind) in itertools.product((True, False), parts):
            memory = remember(known_part, dict(center=center))
            names, _, _, index = join_classes(clf.classes, clf.unsafe, clf.unknown, memory)
            answer = np.array([names.index(n) if n in names else -1 for n in labels[asked_part]])
            jobs[center].append((memory, index, len(names), p[asked_part, 1],
                                 memory.similarity(features[asked_part, 1]), answer, kind))
    best = None
    for values in itertools.product(*GRID.values()):
        settings, loss = dict(zip(GRID, values)), ([], [])
        for memory, index, size, own, similar, answer, kind in jobs[settings['center']]:
            memory.settings = settings
            q = blend(own, similar, memory, index, size, food, food_from)[0]
            loss[kind].append(-np.log(np.where(answer < 0, 0, q[np.arange(len(q)), answer]) + 1e-6))
        score = sum(np.concatenate(part).mean() for part in loss) / 2
        if best is None or score < best[0]:
            best = score, settings
    settings = best[1]
    print('settings chosen on the development half:', settings, flush=True)

    # ---- score, once
    sharp = np.isin(labels[test_rows], SHARP)
    shared = np.isin(labels[test_rows], SHARED)
    where = authors[test_rows]

    def score(q, names, unsafe):
        right = (names[q.argmax(1)] == labels[test_rows]).astype(float)
        alarm, calm = status(q, unsafe, threshold)
        return dict(right_shared=right[shared], right_all=right, sharp_unsafe=alarm[sharp].astype(float),
                    sharp_safe=calm[sharp].astype(float), other_unsafe=alarm[~sharp].astype(float),
                    called_food=(q[:, food].max(1) >= food_from).astype(float),
                    sure_wrong=((alarm | calm) & (right == 0)).astype(float))
    groups = dict(right_shared=where[shared], right_all=where, sharp_unsafe=where[sharp],
                  sharp_safe=where[sharp], other_unsafe=where[~sharp], called_food=where, sure_wrong=where)
    results = {'network, middle of the box (old)': score(p[test_rows, 0], np.array(clf.classes), clf.unsafe),
               'network, whole box': score(p[test_rows, 1], np.array(clf.classes), clf.unsafe)}
    for n in (5, 10, 20):
        draws = [score(*ask(remember(pick(dev_rows, labels, authors, n, np.random.default_rng(100 + s)), settings),
                            test_rows)) for s in range(20)]
        results[f'whole box + memory, {n} photos per object'] = {k: np.mean([d[k] for d in draws], 0) for k in draws[0]}
    report = dict(checkpoint=str(args.ckpt), objects=len(labels), photographers=len(set(authors)),
                  test_objects={n: int((labels[test_rows] == n).sum()) for n in sorted(set(labels))},
                  settings=settings, results={})
    print(f"{'':44s}{'right (3 shared)':>18s}{'right (all)':>13s}{'sharp=unsafe':>14s}{'sharp=safe':>12s}{'other=unsafe':>14s}{'called food':>13s}{'sure but wrong':>16s}")
    for name, r in results.items():
        report['results'][name] = {k: dict(mean=round(float(v.mean()), 4), range95=interval(v, groups[k])) for k, v in r.items()}
        print(f"{name:44s}{r['right_shared'].mean():18.1%}{r['right_all'].mean():13.1%}{r['sharp_unsafe'].mean():14.1%}"
              f"{r['sharp_safe'].mean():12.1%}{r['other_unsafe'].mean():14.1%}{r['called_food'].mean():13.1%}{r['sure_wrong'].mean():16.1%}", flush=True)
    old, whole, full = (results[n] for n in list(results)[:2] + list(results)[-1:])
    for title, before, after in (('crop fix alone', old, whole), ('memory on top of it', whole, full), ('both', old, full)):
        change = {k: dict(mean=round(float((after[k] - before[k]).mean()), 3), range95=interval(after[k] - before[k], groups[k]))
                  for k in groups}
        report[f'change: {title}'] = change
        print(f'change, {title}:', '; '.join(f"{k} {c['mean']:+.1%} [{c['range95'][0]:+.1%}, {c['range95'][1]:+.1%}]"
                                               for k, c in change.items() if k != 'called_food'))
    (out / f'report_{args.ckpt.parent.name}.json').write_text(json.dumps(report, indent=1), encoding='utf-8')


if __name__ == '__main__':
    main()
