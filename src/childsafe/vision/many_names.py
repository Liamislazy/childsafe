"""A finer name for each object near a hand or a mouth: one of configs/ten_vat.txt instead of YOLO's 80.

The name comes from two sources: the name branch of the crop classifier (vision/name_branch.py), which was asked about
these boxes anyway, and YOLO's own name with its score. Their weights are fitted on development photos and kept in names.pt.
One picture is often misleading, so an object's scores are averaged over the last moments.

YOLO's name keeps deciding what the rules are about; a finer name is for people to read. It changes the level in two
cases only (Detection.kind), both when the added-up probability of a whole group is high:
  - 'food': soft food that YOLO has no name for is treated like the food it knows. Small hard food (nuts, grapes, sweets)
    is not: it is what children choke on;
  - 'hazard': something small, sharp or poisonous that YOLO took for a cup or a toy no longer counts as harmless.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from childsafe.vision.tracking import iou
from childsafe.vision.vocabulary import COCO_SPELLING, read

HAZARD_GROUPS = ('nhỏ, dễ hóc', 'sắc, nhọn', 'độc, bỏng, điện')
FOOD_GROUP = 'đồ ăn'


def evidence(score):
    """What YOLO's name is worth at this score: nothing at 0.1, more the surer it is."""
    score = min(max(float(score), 1e-4), 1 - 1e-4)
    return max(0., float(np.log(score / (1 - score))) + 2.2)


def _log_softmax(x):
    x = x - x.max()
    return x - np.log(np.exp(x).sum())


class ManyNames:
    def __init__(self, classifier, cfg, detector_file=''):
        c = cfg.get('many_names', {})
        self.names = getattr(getattr(classifier, 'base', classifier), 'names', None)
        self.on = bool(c.get('enabled', False) and self.names is not None and hasattr(classifier, 'batch_with_names'))
        self.show_from, self.half_life = c.get('min_conf', .5), c.get('half_life_s', 1.)
        self.food_from, self.hazard_from = c.get('food_from', 1.1), c.get('hazard_from', 1.1)
        self.forget_s = float(cfg.get('temporal', {}).get('max_gap_s', .5))
        self.tracks = []                       # {'box', 't', 'sum', 'weight', 'kind'}
        if not self.on:
            return
        self.use_detector(detector_file)
        policy = cfg.get('hazard_policy', {})
        self.hazards = set(policy.get('mouth_hazards', {})) | set(policy.get('supplemental_hazards', {}))
        self.known = read()
        words = self.names.names
        self.place = {n: i for i, n in enumerate(words)}
        groups = [self.known[n][1] if n in self.known else '' for n in words]
        hard = set(c.get('hard_food', []))
        self.food = np.array([g == FOOD_GROUP and n not in hard for g, n in zip(groups, words)])
        self.hazard = np.array([g in HAZARD_GROUPS or n in hard for g, n in zip(groups, words)])

    def use_detector(self, file):
        if self.on:
            fitted = self.names.weights
            self.weights = fitted.get(file) or next(iter(fitted.values()), [1., .7])

    def reset(self):
        self.tracks = []

    def reading(self, scores, label, conf):
        """Log-scores of all names for one box, from the branch's scores and YOLO's name."""
        out = self.weights[0] * _log_softmax(np.where(self.names.seen, scores, -1e4).astype(np.float64))
        at = self.place.get(COCO_SPELLING.get(label, label))
        if at is not None and self.names.seen[at]:
            out[at] += self.weights[1] * evidence(conf)
        return _log_softmax(np.maximum(out, -60.))

    def __call__(self, objects, readings, t):
        """The same objects with name, name_conf and kind. readings: {whole-pixel box: reading()} of this picture."""
        if not self.on:
            return objects
        before, now, out = [k for k in self.tracks if 0 <= t - k['t'] <= self.forget_s], [], []
        for d in objects:
            track = next((k for k in now if iou(k['box'], d.box) > .7), None)
            if track is None:
                old = max(before, key=lambda k: iou(k['box'], d.box), default=None)
                track = dict(box=d.box, t=t, sum=0., weight=0., kind='')
                if old is not None and iou(old['box'], d.box) >= .5:
                    before.remove(old)
                    fade = .5 ** ((t - old['t']) / self.half_life)
                    track.update(sum=old['sum'] * fade, weight=old['weight'] * fade, kind=old['kind'])
                now.append(track)
                box = max(readings, key=lambda b: iou(b, d.box), default=None)
                if box is not None and iou(box, d.box) > .8:
                    track['sum'], track['weight'] = track['sum'] + readings[box], track['weight'] + 1.
            out.append(self._named(d, track))
        self.tracks = now + before
        return out

    def _named(self, d, track):
        if track['weight'] < .05:
            return d
        p = np.exp(_log_softmax(track['sum'] / track['weight']))
        food, hazard = float(p[self.food].sum()), float(p[self.hazard].sum())
        keep = .8                              # a kind once given stays until its probability has clearly dropped
        kind = ('food' if food >= self.food_from * (keep if track['kind'] == 'food' else 1.) else
                'hazard' if hazard >= self.hazard_from * (keep if track['kind'] == 'hazard' else 1.) else '')
        track['kind'] = kind
        best = int(p.argmax())
        name, conf = self.names.names[best], float(p[best])
        if conf < self.show_from or (d.label in self.hazards and d.label != 'pen' and not self.hazard[best]):
            name, conf = '', 0.                # a warning about a knife must not read "spoon"
        return replace(d, name=name, name_conf=conf, kind=kind)
