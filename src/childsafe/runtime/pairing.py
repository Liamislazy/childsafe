"""Pair frames of two unsynchronised cameras, and measure how far apart their clocks really are.

USB webcams have no shared shutter. A frame's timestamp here is when the computer received it, so
a camera with a slower internal pipeline looks 'later' by a constant amount that timestamps cannot
show. estimate_offset() measures that constant from a light both cameras see flashing.
"""
from __future__ import annotations

from collections import deque
import math
from threading import Lock

import numpy as np


class PairBuffer:
    """Recent camera-B packets; gives each camera-A packet the closest one, never reusing it."""
    def __init__(self, max_gap_s=.05, offset_s=0., size=12):
        self.max_gap, self.offset = max_gap_s, offset_s
        self.items, self.lock = deque(maxlen=size), Lock()

    def add(self, packet):
        with self.lock:
            self.items.append(packet)

    def match(self, a):
        """(packet, gap_s) or (None, nan). gap_s = B minus A after removing the constant offset."""
        with self.lock:
            good = [p for p in self.items if p.source_ok and p.frame is not None]
            if not a.source_ok or a.frame is None or not good:
                return None, math.nan
            gap = lambda p: p.received_t - self.offset - a.received_t
            best = min(good, key=lambda p: abs(gap(p)))
            if abs(gap(best)) > self.max_gap:
                return None, math.nan
            while self.items and self.items[0] is not best:      # older ones can no longer be closest
                self.items.popleft()
            self.items.popleft()
            return best, gap(best)


def estimate_offset(t_a, light_a, t_b, light_b, max_offset_s=.4, step_s=.002):
    """(offset_s, correlation): how much later camera B reports the same brightness changes than A.

    Subtract the offset from B's timestamps. Returns (nan, correlation) when the two brightness
    traces do not agree well enough (< .6), e.g. no flashing light in one view.
    """
    t_a, t_b = np.asarray(t_a, float), np.asarray(t_b, float)
    if len(t_a) < 10 or len(t_b) < 10:
        return math.nan, math.nan
    lo, hi = max(t_a[0], t_b[0]) + max_offset_s, min(t_a[-1], t_b[-1]) - max_offset_s
    if hi - lo < 1.:
        return math.nan, math.nan
    grid = np.arange(lo, hi, step_s)
    norm = lambda v: (v - v.mean()) / v.std() if v.std() > 1e-6 else None
    a = norm(np.interp(grid, t_a, light_a))
    if a is None:
        return math.nan, math.nan
    best = (-1., math.nan)
    for shift in np.arange(-max_offset_s, max_offset_s + step_s / 2, step_s):
        b = norm(np.interp(grid + shift, t_b, light_b))
        if b is not None:
            best = max(best, (float((a * b).mean()), float(shift)))
    return (best[1] if best[0] >= .6 else math.nan), best[0]
