"""One object, one name: YOLO names every frame from scratch, so one phone can be a phone, a donut and a pen in a second.

Each object's names are added up over the last moments (score, fading) and the strongest name is used. Doubt still warns:
  - a known hazard (knife, scissors, pen...) keeps YOLO's name at once, whatever the object was called before, and never
    names or holds back what comes after it: a spoon that replaces a knife is a spoon;
  - a quiet name (food, cup, chair...) takes over from a name that alerts only when it has gathered more;
  - a name that alerts takes over from a quiet one at once.
Names YOLO can hardly know (detector.steady_names.doubtful) are never shown and count for nothing. The object stays, as
UNCLEAR, which alerts like any object nobody named.
"""
from __future__ import annotations

from dataclasses import replace

from childsafe.vision.tracking import iou

UNCLEAR = 'unclear object'


def quiet_names(cfg):
    """Names that raise no alert or only a word on the screen (configs: food, object_harm)."""
    harm, food = cfg.get('object_harm', {}), cfg.get('food', {})
    names = set(food.get('detector_labels', [])) if food.get('enabled', False) else set()
    if harm.get('enabled', False):
        names |= {n for kind in ('harmless', 'watch', 'too_big') for n in harm.get(kind, [])}
    return names


class SteadyNames:
    def __init__(self, cfg):
        c = cfg.get('detector', {}).get('steady_names', {})
        policy = cfg.get('hazard_policy', {})
        self.on = bool(c.get('enabled', False))
        self.half_life = float(c.get('half_life_s', 1.))
        self.same_place = float(c.get('same_place_iou', .5))
        self.forget_s = float(cfg.get('temporal', {}).get('max_gap_s', .5))
        self.doubtful = set(c.get('doubtful', []))
        sharp = set(policy.get('mouth_hazards', {}))
        self.hazards = sharp | set(policy.get('supplemental_hazards', {}))
        self.quiet = quiet_names(cfg) - self.hazards
        self.decisive = self.quiet | sharp
        self.reset()

    @property
    def may_rename(self):
        """For objects.same_object: the names that decide the level, or None when every new name is a new object (off)."""
        return self.decisive if self.on else None

    def reset(self):
        self.tracks = []                       # {'box', 't', 'votes': {name: gathered score}}

    def __call__(self, objects, t):
        """The same boxes and scores with the names to go on with. `t`: when the picture was taken."""
        if not self.on:
            return objects
        before = [k for k in self.tracks if 0 <= t - k['t'] <= self.forget_s]
        now, mine = [], []
        for d in sorted(objects, key=lambda d: -d.confidence):
            # Two boxes on one object vote together.
            track = next((k for k in now if iou(k['box'], d.box) > .7), None)
            if track is None:
                old = max(before, key=lambda k: iou(k['box'], d.box), default=None)
                votes = {}
                if old is not None and iou(old['box'], d.box) >= self.same_place:
                    before.remove(old)
                    fade = .5 ** ((t - old['t']) / self.half_life)
                    votes = {n: v * fade for n, v in old['votes'].items()}
                track = dict(box=d.box, t=t, votes=votes)
                now.append(track)
            track['votes'][d.label] = track['votes'].get(d.label, 0.) + d.confidence
            mine.append((d, track))
        self.tracks = now + before             # an object missed in one picture keeps its votes
        names = {id(d): self._name(d.label, track['votes']) for d, track in mine}
        return [d if names[id(d)] == d.label else replace(d, label=names[id(d)]) for d in objects]

    def _name(self, seen, votes):
        if seen in self.hazards:
            return seen
        warns = {n: v for n, v in votes.items() if n not in self.quiet | self.doubtful | self.hazards}
        quiet = {n: v for n, v in votes.items() if n in self.quiet}
        if seen in self.quiet and max(quiet.values()) >= max(warns.values(), default=0.):
            return max(quiet, key=quiet.get)
        return max(warns, key=warns.get) if warns else UNCLEAR
