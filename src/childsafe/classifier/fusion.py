"""Several classifiers, several views of one object, and a miss-rate guarantee per physical object.

1. Experts: networks with different architectures. Each is temperature-calibrated, then pooled by the
   geometric mean of their probabilities (logarithmic opinion pool).
2. Views: the same pooling over several looks at one object. The mean (not the sum) of log-probabilities
   is used because views of one object are strongly dependent and must not count as new evidence.
3. Guarantee: thresholds are calibrated per object, not per image. Copies of one photo are not independent,
   so image-level calibration overstates how much data there is. The average-risk version is conformal risk
   control (Angelopoulos et al., arXiv 2208.02814) with one loss per group, the idea of hierarchical
   conformal prediction (Lee, Barber & Willett, arXiv 2306.06342).

Guarantees hold only for new objects drawn like the calibration objects. A webcam is a different source:
it needs its own calibration set.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-12


def pool(probs, axis=0):
    """Normalised geometric mean over `axis`; the last axis holds the classes."""
    logs = np.log(np.asarray(probs, float) + EPS).mean(axis)
    out = np.exp(logs - logs.max(-1, keepdims=True))
    return out / out.sum(-1, keepdims=True)


def pool_views(probs, groups):
    """One pooled row per object. Returns (unique groups, probabilities)."""
    probs, groups = np.asarray(probs), np.asarray(groups)
    names = np.unique(groups)
    return names, np.stack([pool(probs[groups == g]) for g in names])


def _just_below(x):
    return float(np.nextafter(x, -np.inf))


def mean_risk_threshold(p_unsafe, groups, alpha):
    """Largest t so that calling an object safe when p_unsafe <= t misses at most `alpha` of the views of a
    new unsafe object on average. Inputs are unsafe calibration images only. -1 means "never call it safe"."""
    p, g = np.asarray(p_unsafe, float), np.asarray(groups)
    names, inverse, counts = np.unique(g, return_inverse=True, return_counts=True)
    budget = alpha * (len(names) + 1) - 1          # the unseen object is counted as a complete miss
    if budget < 0:
        return -1.
    values, position = np.unique(p, return_inverse=True)
    misses = np.cumsum(np.bincount(position, weights=1. / counts[inverse]))
    over = np.flatnonzero(misses > budget + 1e-9)
    return _just_below(values[over[0]]) if len(over) else float(values[-1])


def high_probability_threshold(p_unsafe, groups, alpha, delta=.1):
    """Stronger: with probability 1-delta over the calibration set, at most `alpha` of new unsafe objects
    have ANY view called safe. Exact binomial order-statistic bound. -1 when there are too few objects."""
    from scipy.stats import binom
    p, g = np.asarray(p_unsafe, float), np.asarray(groups)
    worst = np.sort([p[g == u].min() for u in np.unique(g)])
    allowed = np.flatnonzero(binom.cdf(np.arange(len(worst)), len(worst), alpha) <= delta)
    return _just_below(worst[allowed[-1]]) if len(allowed) else -1.


class FusedClassifier:
    """Same call and result as ObjectClassifier, from several checkpoints with identical classes."""

    def __init__(self, checkpoints, device=None, members=None):
        from childsafe.vision.object_classifier import ObjectClassifier
        self.members = members or [ObjectClassifier(str(c), device) for c in checkpoints]
        first = self.members[0]
        if any(list(m.classes) != list(first.classes) for m in self.members):
            raise ValueError('fused checkpoints must share the same classes in the same order')
        self.classes, self.unsafe, self.unknown = first.classes, first.unsafe, first.unknown

    def probabilities(self, rgb, box=None):
        return pool([m.probabilities(rgb, box) for m in self.members])

    def speed_up(self):
        for m in self.members:
            m.speed_up()

    def batch(self, rgb, boxes):
        return pool([m.batch(rgb, boxes) for m in self.members])

    def __call__(self, rgb, box=None):
        return describe(self.probabilities(rgb, box), self)


def describe(p, model, raw=None):
    top = np.argsort(-p)[:3]
    raw = p if raw is None else raw
    return {"p_unsafe_raw": float(raw[model.unsafe].sum()), "p_unsafe_cal": float(p[model.unsafe].sum()),
            "obj_class": model.classes[top[0]], "obj_conf": float(p[top[0]]),
            "p_unknown_cal": float(p[model.unknown].sum()),
            "top3": [(model.classes[i], float(p[i])) for i in top]}
