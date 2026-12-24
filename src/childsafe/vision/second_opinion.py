"""Ask the crop classifier about boxes YOLO is unsure of, before anything else in the frame uses them.

On everyday photos YOLO puts a box on many more knives, forks and scissors than it is sure about: most of what it
misses at confidence 0.35 is there at 0.10, among many wrong boxes. So the detector passes on boxes from
detector.second_opinion.from_conf, and
  - a weak box (below detector.object_min_conf) stays only when the classifier sees a sharp object in it;
  - a box the two together make probable enough gets the sharp name and their joint confidence.
The classifier can raise a box, never lower or rename one YOLO is confident about: a crop network must not be able to
veto the detector. The joint probability is a logistic regression on the two scores. The rest of the app reads confidence
on YOLO's scale, where 0.6 is nearly certain, so the probability is translated: min_joint becomes object_min_conf, and
sure_joint, from which there are no more false boxes than YOLO alone gives at 0.35, becomes 0.6. All of this is fitted on
development photos (scripts/evaluate_everyday.py --fit --publish) and kept in the classifier's checkpoint. A classifier
without it gives no second opinion.
"""
from __future__ import annotations

from dataclasses import replace
import math
import time

import numpy as np

from childsafe.vision.tracking import iou


def _logit(p):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def joint_confidence(conf, named_sharp, p_sharp, weights):
    """weights: [constant, detector score, YOLO already says sharp, classifier score]."""
    a, b, c, d = weights
    return 1 / (1 + np.exp(-(a + b * _logit(conf) + c * np.asarray(named_sharp, float) + d * _logit(p_sharp))))


def distinct(boxes, labels, conf, sharp, weak=.35, sure=.6, same=.7):
    """Which boxes to go on with. YOLO often puts several weak boxes on one object: the one with a sharp name stays, else
    the most confident. A weak box on top of something YOLO is sure is harmless goes. Boxes from `weak` up always stay."""
    first = lambda i: (labels[i] not in sharp and conf[i] >= sure, labels[i] in sharp, conf[i])
    kept = []
    for i in sorted(range(len(boxes)), key=first, reverse=True):
        if conf[i] >= weak or all(iou(boxes[i], boxes[k]) <= same for k in kept):
            kept.append(i)
    return sorted(kept)


def _gap(box, x, y):
    return math.hypot(max(box[0] - x, 0., x - box[2]), max(box[1] - y, 0., y - box[3]))


def _hands_and_mouth(lm):
    from childsafe.vision.geometry import face_measures
    points = [tuple(hand[:, :2].mean(0)) for hand in lm.hands]
    return points + ([tuple(face_measures(lm.face)['mouth'])] if lm.face is not None else [])


class SecondOpinion:
    def __init__(self, classifier, cfg, detector_file=''):
        dc = cfg.get('detector', {})
        so = dc.get('second_opinion', {})
        self.classifier = classifier
        self.weak = dc.get('object_min_conf', .35)          # YOLO boxes below this need the classifier
        self.sure = cfg.get('rules', {}).get('held_sharp_min_conf', .6)
        self.many_names = None                              # vision/many_names.ManyNames: names from the same pass
        self.use_detector(detector_file)
        self.keep = so.get('min_joint', .5)
        self.at_most = int(so.get('max_boxes', 6))
        self.allowed_s, self.per_box_s = so.get('max_ms', 25) / 1000, 0.   # a slow computer asks about fewer boxes
        names = list(getattr(classifier, 'classes', ()))
        self.sharp = [n for n in so.get('labels', ['fork', 'knife', 'scissors', 'pen']) if n in names]
        self._columns = [names.index(n) for n in self.sharp]
        # Half of the sharp objects YOLO only finds under another name are spoons to it; other names are not worth asking.
        self.lower = {n: so.get('from_conf', .1) for n in so.get('weak_labels', ['fork', 'knife', 'scissors', 'pen', 'spoon'])}
        self.per_call_s = 0.                                # what a second look usually takes: not started without that much time
        self.reuse_s = so.get('reuse_ms', 300) / 1000       # an answer about a box that has hardly moved stays valid
        self._recent = []                                   # (time, box, (class probabilities, name scores))
        self.answers = {}                                   # {whole-pixel box: class probabilities} of this frame
        self.readings = {}                                  # {whole-pixel box: scores of the many names} of this frame
        self.ready = bool(so.get('enabled') and self.weights and self.sharp and hasattr(classifier, 'batch'))

    def use_detector(self, file):
        """Take what was fitted for this network with that detector (weights file name); for an unknown one the first."""
        known = getattr(self.classifier, 'second_opinion', None) or {}
        fitted = known.get(file) or next(iter(known.values()), {})
        self.weights, self.sure_joint = fitted.get('weights'), fitted.get('sure_joint', .95)
        if self.many_names is not None:
            self.many_names.use_detector(file)

    @property
    def names(self):
        """What it can call an object, e.g. a pen, which YOLO has no name for."""
        return list(self.sharp) if self.ready else []

    def _order(self, objects, people):
        """Boxes nearest to a hand or a mouth first: only those can become somebody's object."""
        points = [p for lm in people.values() if lm is not None for p in _hands_and_mouth(lm)]
        if not points:
            return sorted(objects, key=lambda d: -d.confidence)
        return sorted(objects, key=lambda d: min(_gap(d.box, *p) for p in points))

    def _classify(self, rgb, ask):
        """(class probabilities, reading of the many names or None) for each (detection, box)."""
        boxes = [box for _, box in ask]
        if self.many_names is None or not self.many_names.on:
            return [(a, None) for a in self.classifier.batch(rgb, boxes)]
        p, names = self.classifier.batch_with_names(rgb, boxes)
        return [(a, self.many_names.reading(n, d.label, d.confidence)) for a, n, (d, _) in zip(p, names, ask)]

    def __call__(self, rgb, objects, people, deadline=None, clock=None):
        """The frame's objects after the second look. Without time or classifier: YOLO's own boxes from `weak` up."""
        self.answers, self.readings = {}, {}
        strong = [d for d in objects if d.confidence >= self.weak]
        objects = [objects[i] for i in distinct([d.box for d in objects], [d.label for d in objects],
                                                [d.confidence for d in objects], self.sharp, self.weak, self.sure)]
        if not self.ready:
            return strong
        h, w = rgb.shape[:2]
        ask, most = [], self.at_most
        if self.per_box_s:
            most = max(1, min(most, int(self.allowed_s / self.per_box_s)))
        for d in self._order([d for d in objects if d.confidence < self.sure or d.label not in self.sharp], people):
            box = max(0, int(d.box[0])), max(0, int(d.box[1])), min(w, int(d.box[2])), min(h, int(d.box[3]))
            if box[2] - box[0] > 8 and box[3] - box[1] > 8:
                ask.append((d, box))
            if len(ask) == most:
                break
        if not ask:
            return strong
        started = time.perf_counter()
        self._recent = [r for r in self._recent if 0 <= started - r[0] < self.reuse_s]
        answers = [next((a for _, b, a in self._recent if iou(b, box) >= .8), None) for _, box in ask]
        new = [i for i, a in enumerate(answers) if a is None]
        if new and deadline is not None and clock() + self.per_call_s >= deadline:
            self.per_call_s *= .8                           # or one slow start would switch the second look off for good
            ask, answers = [x for x, a in zip(ask, answers) if a is not None], [a for a in answers if a is not None]
            new = []
            if not ask:
                return strong
        if new:
            for i, a in zip(new, self._classify(rgb, [ask[i] for i in new])):
                answers[i] = a
                self._recent.append((started, ask[i][1], a))
            took = time.perf_counter() - started
            self.per_call_s = .8 * self.per_call_s + .2 * took if self.per_call_s else took
            took /= len(new)
            self.per_box_s = .8 * self.per_box_s + .2 * took if self.per_box_s else took
        self.answers = {b: a for (_, b), (a, _) in zip(ask, answers)}      # the held object need not be classified again
        self.readings = {b: r for (_, b), (_, r) in zip(ask, answers) if r is not None}
        p = np.stack([a for a, _ in answers])[:, self._columns]
        joint = joint_confidence([d.confidence for d, _ in ask], [d.label in self.sharp for d, _ in ask], p.sum(1), self.weights)
        out = {id(d): d for d in strong}
        for (d, _), row, q in zip(ask, p, joint):
            confident_other = d.label not in self.sharp and d.confidence >= self.sure
            if q >= self.keep and not confident_other:
                label = d.label if d.label in self.sharp else self.sharp[int(row.argmax())]
                q = float(np.interp(q, [self.keep, max(self.sure_joint, self.keep + .01), 1.], [self.weak, self.sure, 1.]))
                out[id(d)] = replace(d, label=label, confidence=max(q, d.confidence if d.label == label else 0.))
        return [out[id(d)] for d in objects if id(d) in out]
