"""Coarse child/adult guess for one tracked person, from body proportions.

A young child's head is large compared with body height; an adult's is small. We compare the
MediaPipe face width (cheek to cheek, pixels) with the height of the YOLO person box. That ratio
only means something when the whole body is in the box and the person stands upright, so a frame
counts as evidence only when the box clears the top and bottom of the image by a margin and is
clearly taller than it is wide. Sitting, cropped, lying, overlapping or partly hidden people give
no evidence and stay 'unknown'.

Safety: only 'adult' changes behaviour (its alerts are not raised). 'unknown' and 'child' alert
exactly as before, so every doubt falls on the side of warning. Looking down from a raised camera
makes the head look larger, which also pushes towards 'child'.

The thresholds are untuned starting values chosen by reasoning, not measured. They have not been
checked on real children (we do not film children, docs/ethics.md) and must be checked on adult
and doll dev sessions before anyone relies on them.
"""
from __future__ import annotations

from collections import deque
import math
import statistics

ADULT, CHILD, UNKNOWN = 'adult', 'child', 'unknown'


class AgeGroupEstimator:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.adult_max = cfg.get('adult_max_face_ratio', .10)
        self.child_min = cfg.get('child_min_face_ratio', .13)
        if not 0 < self.adult_max < self.child_min:
            raise ValueError('age_group needs 0 < adult_max_face_ratio < child_min_face_ratio')
        self.edge = cfg.get('edge_margin_frac', .02)
        self.aspect = cfg.get('min_upright_aspect', 1.6)
        self.min_samples = cfg.get('min_samples', 10)
        self.ratios = deque(maxlen=max(cfg.get('window', 20), self.min_samples))
        self.group = UNKNOWN

    def reset(self):
        self.ratios.clear()
        self.group = UNKNOWN

    def usable(self, box, face_width, frame_h) -> bool:
        x0, y0, x1, y1 = box
        bw, bh = x1 - x0, y1 - y0
        return (bw > 0 and bh > 0 and face_width is not None and math.isfinite(face_width)
                and face_width > 0 and y0 >= self.edge * frame_h and y1 <= (1 - self.edge) * frame_h
                and bh >= self.aspect * bw)

    def update(self, box, face_width, frame_h, evidence_ok=True) -> dict:
        """Add one frame. `evidence_ok=False` (e.g. ambiguous ownership) adds nothing.
        The group is the median of the last `window` usable ratios once there are `min_samples`;
        frames without evidence keep the current group."""
        ratio = math.nan
        if evidence_ok and self.usable(box, face_width, frame_h):
            ratio = face_width / (box[3] - box[1])
            self.ratios.append(ratio)
        median = statistics.median(self.ratios) if self.ratios else math.nan
        if len(self.ratios) >= self.min_samples:
            self.group = ADULT if median <= self.adult_max else CHILD if median >= self.child_min else UNKNOWN
        return dict(age_group=self.group, face_body_ratio=ratio, face_body_median=median,
                    age_samples=len(self.ratios))
