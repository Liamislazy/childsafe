"""Make the object memory from example photos (docs/bo_nho_mau.md).

    python scripts/build_memory.py                                   # data/memory_photos/<object>/*.jpg
    python scripts/build_memory.py --photos data/external/openimages/lowspec
    python scripts/build_memory.py --danger key button               # objects the project has no rule for yet

One folder per object, named like the network's classes where they exist (knife, fork, spoon, scissors, fruit,
toy, ball...). Fill most of the photo with the object. Photos of objects only, never of children. Only
features are written to outputs/memory/memory.npz; the photos stay where they are.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from childsafe.classifier.memory import ObjectMemory
from childsafe.config import ROOT, live_checkpoint, load_config
from childsafe.data.example_photos import photo_crops
from childsafe.vision.detection import LABEL_ALIASES
from childsafe.vision.object_classifier import ObjectClassifier


def is_dangerous(name, clf, cfg, extra=()):
    """The network's own label where it has the class, else the hazard rules, else only if asked for."""
    if name in clf.classes:
        return bool(clf.unsafe[list(clf.classes).index(name)])
    policy = cfg['hazard_policy']
    return name in extra or name in policy['mouth_hazards'] or name in policy['supplemental_hazards']


def build(clf, crops, cfg, per_object=20, extra=(), min_photos=5):
    count, features, labels = {}, [], []
    for crop, _, _, name, _ in crops:
        name = LABEL_ALIASES.get(name, name)        # the app's own names, or detector and memory would disagree
        if count.get(name, 0) >= per_object:
            continue
        count[name] = count.get(name, 0) + 1
        rgb = np.asarray(crop)
        whole = (0, 0, rgb.shape[1], rgb.shape[0]) if clf.context else None      # framed as the app will frame the object
        for view in (rgb, np.ascontiguousarray(rgb[:, ::-1])):      # and its mirror image
            features.append(clf.logits_and_features(view, whole)[1][0])
            labels.append(name)
    few = {n for n in count if count[n] < min_photos}               # one or two photos are too few to trust
    if not set(count) - few:
        raise SystemExit(f'no object has {min_photos} example photos')
    keep = [i for i, n in enumerate(labels) if n not in few]
    labels, features = [labels[i] for i in keep], [features[i] for i in keep]
    for n in few:
        print(f'{n}: only {count.pop(n)} photos, left out')
    return ObjectMemory(np.array(features), labels, {n: is_dangerous(n, clf, cfg, extra) for n in count},
                        clf.checksum), count


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--photos', type=Path, default=ROOT / 'data/memory_photos')
    ap.add_argument('--ckpt', type=Path, default=live_checkpoint())
    ap.add_argument('--out', type=Path, default=None, help='default: object_memory.file of the config')
    ap.add_argument('--per-object', type=int, default=20)
    ap.add_argument('--danger', nargs='*', default=[], help='names of further dangerous objects')
    args = ap.parse_args()
    if not args.photos.is_dir():
        raise SystemExit(f'no folder {args.photos}: make one sub-folder per object with close-up photos in it')
    cfg = load_config()
    clf = ObjectClassifier(str(args.ckpt))
    if clf.second_opinion and not cfg['object_memory'].get('with_everyday_networks'):
        print('Note: this network does worse with a memory, so the app will not use the file unless '
              'object_memory.with_everyday_networks is true (docs/bo_nho_mau.md).')
    memory, count = build(clf, photo_crops(args.photos), cfg, args.per_object, args.danger)
    out = args.out or Path(cfg['object_memory']['file'])
    out.parent.mkdir(parents=True, exist_ok=True)
    memory.save(out)
    for name, n in sorted(count.items()):
        note = '  few photos: take at least 10' if n < 10 else ''
        print(f"{name:16s}{n:4d} photos  {'dangerous' if memory.unsafe[name] else 'not dangerous'}{note}")
    if not set(count) & set(cfg['food']['classifier_classes']):
        print("no food photos: a confident food answer of the network is left as it is")
    print(f'saved {out} ({out.stat().st_size / 1e6:.1f} MB)')


if __name__ == '__main__':
    main()
