"""Object memory: recognise objects from a few example photos, without training the network again.

The trained network turns every crop into a list of numbers (its features). The memory keeps the features
of the example photos. A new crop is compared with all of them; the more it looks like the examples, the
more the memory's answer counts, and an object unlike every example keeps the network's own answer:

    p = (1 - w) * p_network + w * p_memory,    w = max_weight * sigmoid(gate * (best_similarity - like))

Food is the exception. A confident "food" changes the alert (food.classifier_min_conf), so while the memory
has no example of that food class, such an answer of the network is left as it is (`keep` below).

Ideas from Prototypical Networks (arXiv 1703.05175) and Tip-Adapter (doi 10.1007/978-3-031-19833-5_29).
Only features and labels are stored, never the photos.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from zipfile import BadZipFile

import numpy as np

# sharpness: how much closer examples outweigh farther ones. Chosen by scripts/evaluate_memory.py on the
# development photographers only; a memory file carries the values it was built with.
DEFAULTS = dict(sharpness=32., like=.4, gate=10., max_weight=.97, center=True)
FORMAT = 1


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


@dataclass
class ObjectMemory:
    features: np.ndarray                 # one row per stored view, straight from the network
    labels: list                         # object name of each row
    unsafe: dict                         # object name -> dangerous or not
    checkpoint: str                      # sha256 of the network that made the features
    settings: dict = field(default_factory=dict)

    def __post_init__(self):
        self.features = np.asarray(self.features, np.float32)
        self.labels = [str(l) for l in self.labels]
        if self.features.ndim != 2 or len(self.features) != len(self.labels) or not len(self.labels):
            raise ValueError('object memory needs one label for each row of features')
        if not np.isfinite(self.features).all():
            raise ValueError('object memory holds invalid numbers')
        self.names = sorted(set(self.labels))
        if len(self.names) < 2:
            raise ValueError('object memory needs at least two kinds of object to tell apart')
        if set(self.names) - set(self.unsafe):
            raise ValueError('object memory must say for every object whether it is dangerous')
        self.settings = {**DEFAULTS, **self.settings}
        self.mean = self.features.mean(0) if self.settings['center'] else 0.
        self._rows = _unit(self.features - self.mean)
        member = np.array(self.labels)[None] == np.array(self.names)[:, None]
        self._share = (member / member.sum(1, keepdims=True)).astype(np.float32)   # each object counts equally

    def similarity(self, features):
        """Cosine similarity of each row to every stored view."""
        return _unit(np.atleast_2d(np.asarray(features, np.float32)) - self.mean) @ self._rows.T

    def compare(self, features):
        """Probability of each stored object, and how much to trust it (0..max_weight), per row."""
        return self.judge(self.similarity(features))

    def judge(self, similar):
        s = self.settings
        best = similar.max(1, keepdims=True)
        votes = np.exp(s['sharpness'] * (similar - best)) @ self._share.T
        weight = s['max_weight'] / (1 + np.exp(-s['gate'] * (best[:, 0] - s['like'])))
        return votes / votes.sum(1, keepdims=True), weight

    def save(self, path):
        np.savez_compressed(path, features=self.features, labels=np.array(self.labels),
                            info=json.dumps(dict(format=FORMAT, unsafe=self.unsafe, checkpoint=self.checkpoint,
                                                 settings=self.settings)))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as z:
            info = json.loads(str(z['info']))
            if info.get('format') != FORMAT:
                raise ValueError('unknown object memory format')
            return cls(z['features'], z['labels'].tolist(), info['unsafe'], info['checkpoint'], info['settings'])


def join_classes(classes, unsafe, unknown, memory):
    """The network's classes followed by the objects only the memory knows."""
    new = [n for n in memory.names if n not in classes]
    names = list(classes) + new
    index = np.array([names.index(n) for n in memory.names])
    return (names, np.concatenate([unsafe, [bool(memory.unsafe[n]) for n in new]]).astype(bool),
            np.concatenate([unknown, np.zeros(len(new), bool)]).astype(bool), index)


def blend(p, similar, memory, index, size, keep=(), keep_from=.8):
    """Mix network probabilities (rows of p) with the memory's, over the joined class list.

    keep: positions of network classes; where one reaches keep_from, the network's answer stands."""
    votes, weight = memory.judge(similar)
    if len(keep):
        weight = np.where(p[:, list(keep)].max(1) >= keep_from, 0., weight)
    share = weight[:, None]
    out = np.zeros((len(votes), size))
    out[:, :p.shape[1]] = p * (1 - share)
    out[:, index] += votes * share
    return out, weight


class MemoryClassifier:
    """Same call and result as ObjectClassifier, helped by an object memory."""

    def __init__(self, base, memory: ObjectMemory, food=(), food_from=.8):
        if memory.checkpoint != getattr(base, 'checksum', None):
            raise ValueError('this object memory was built with another network; build it again')
        clash = [n for n in memory.names if n in base.classes
                 and bool(base.unsafe[list(base.classes).index(n)]) != bool(memory.unsafe[n])]
        if clash:
            raise ValueError(f"object memory disagrees with the network on what is dangerous: {', '.join(clash)}")
        self.base, self.memory = base, memory
        self.classes, self.unsafe, self.unknown, self._index = join_classes(
            base.classes, base.unsafe, base.unknown, memory)
        self._keep_from = food_from
        self.second_opinion = getattr(base, 'second_opinion', None)
        self._keep = [i for i, n in enumerate(base.classes) if n in food and n not in memory.names]

    def probabilities(self, rgb, box=None):
        return self(rgb, box, full=True)

    def speed_up(self):
        self.base.speed_up()

    def batch(self, rgb, boxes):
        return np.stack([self.probabilities(rgb, b) for b in boxes])

    def __call__(self, rgb, box=None, full=False):
        from childsafe.classifier.calibration import softmax
        from childsafe.classifier.fusion import describe
        logits, features = self.base.logits_and_features(rgb, box)
        p, weight = blend(softmax(logits, self.base.temperature), self.memory.similarity(features),
                          self.memory, self._index, len(self.classes), self._keep, self._keep_from)
        if full:
            return p[0]
        return {**describe(p[0], self), 'memory_weight': float(weight[0])}


def with_memory(base, cfg):
    """The object classifier, helped by its memory when the configured file exists and fits."""
    from pathlib import Path
    from childsafe.evaluation.sessions import file_hash
    file = cfg.get('object_memory', {}).get('file')
    if not file or not Path(file).is_file():
        return base
    if getattr(base, 'second_opinion', None) and not cfg['object_memory'].get('with_everyday_networks'):
        print(f'object memory {file} not used: this network learned from everyday photos and does worse with it '
              '(docs/bo_nho_mau.md)')
        return base
    try:
        food = cfg.get('food', {})
        clf = MemoryClassifier(base, ObjectMemory.load(file), food.get('classifier_classes', ()),
                               food.get('classifier_min_conf', .8))
        clf.memory_sha256 = file_hash(file)             # recorded with every session, like the network's hash
        return clf
    except (ValueError, KeyError, OSError, BadZipFile) as exc:
        print(f'object memory {file} not used: {exc}')
        return base
