"""Escalate a CAUTION that lasts: the caregiver gets a DANGER-style phone alert.

CAUTION means "a sign, not yet sure". It tends to appear exactly when the camera sees badly (a small
fruit knife, a hand covering the object, a child turned away), so a caregiver who is not watching the
screen must still hear about it if it does not go away. This is a notification policy only: the
alert level shown and written to the session rows stays CAUTION, so evaluation metrics do not change.

Meals are left out: food, a spoon or a bottle at the mouth (object_harm.watch) and a fork held in the hand are
CAUTION for minutes while a child eats, and would otherwise escalate every meal. So are a hand covering the mouth (thumb
sucking) and a hand at the face with no object. Every other CAUTION reason escalates, so an unknown
or new reason errs towards warning.
"""
from __future__ import annotations

import re

from childsafe.alerts.processor import CAUTION, DANGER, HARMLESS_REASON, WATCH_REASON

# Reasons (the processor's English strings) that never escalate.
NO_ESCALATION = {'food near mouth', 'mouth hidden by hand', 'hand near face; no localized object evidence',
                 'safe object at mouth for long'}
# The same for whatever object these two are about: '<label> at the mouth; ...'
QUIET_OBJECT = re.compile('|'.join('[^;]*' + re.escape(text.format('')) for text in (HARMLESS_REASON, WATCH_REASON)))


def escalates(reason: str) -> bool:
    """True when a lasting CAUTION with this reason should reach the phone as urgent. Several
    people's reasons joined with '; ' escalate when any one of them does. An empty reason escalates."""
    reason = reason or ''
    if not reason.strip():
        return True
    rest = reason
    for quiet in NO_ESCALATION:          # some reasons contain '; ' themselves: remove them whole first
        rest = rest.replace(quiet, '')
    rest = QUIET_OBJECT.sub('', rest)
    # '<fork label> held in hand' is a meal; 'possible knife or scissors in hand' still escalates.
    return any(not (part.endswith(' held in hand') and 'knife' not in part and 'scissors' not in part)
               for part in (p.strip() for p in rest.split(';')) if part)


def escalation_text(after_s: float, reason: str, clock: str) -> str:
    """Body of the urgent phone alert (Vietnamese, like the other alert texts)."""
    return f"Dấu hiệu cần chú ý kéo dài {after_s:g} giây, cần kiểm tra ngay: {reason or 'vật nghi ngờ'} · {clock}"


class CautionEscalation:
    """Tracks one CAUTION episode. update() returns True once, when the episode has lasted after_s.

    A short gap (a frame without the sign, up to gap_s) does not end the episode. A DANGER ends the
    need: the caregiver already got the red alert, so the episode counts as escalated.
    """

    def __init__(self, after_s: float = 5., gap_s: float = 1.):
        self.after_s, self.gap_s = float(after_s), float(gap_s)
        self.reset()

    @classmethod
    def from_config(cls, cfg: dict) -> 'CautionEscalation':
        phone = cfg.get('phone_alerts', {}) or {}
        return cls(phone.get('caution_escalate_s', 5.), phone.get('caution_escalate_gap_s', 1.))

    @property
    def enabled(self) -> bool:
        return self.after_s > 0

    def reset(self):
        self.since = None       # start of the current CAUTION episode
        self.last = None        # last time the sign was seen
        self.escalated = False  # no further escalation this episode (sent, or a DANGER was raised)
        self.fired = False      # this episode was escalated from CAUTION

    def update(self, level: int, reason: str, t: float) -> bool:
        if not self.enabled:
            return False
        sign = level >= DANGER or (level == CAUTION and escalates(reason))
        if not sign:
            if self.last is not None and t - self.last > self.gap_s:
                self.reset()
            return False
        if self.since is None or (self.last is not None and t - self.last > self.gap_s):
            self.reset()
            self.since = t
        self.last = t
        if level >= DANGER:
            self.escalated = True
            return False
        if not self.escalated and t - self.since >= self.after_s:
            self.escalated = self.fired = True
            return True
        return False

    @property
    def active(self) -> bool:
        """The current episode was escalated from CAUTION (for the page's note)."""
        return self.fired
