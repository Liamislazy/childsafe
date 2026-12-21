"""Demo-only simulated alerts, switched with keyboard shortcuts on the web page.

The school does not allow real knives or scissors in class, so the presenter needs another way to
show what a DANGER or CAUTION alert looks like. The page draws one of these scenes over the live
view (or a black stage when the camera is off). This demo build shows no on-screen label.

A simulated scene never reaches the alert processor, the session CSV, the annotations or the
real phone-alert quiet times. The phone may receive a copy with the real title. The reason
texts come from the same labels as real alerts, so the page looks the same as a real alert.
"""
from __future__ import annotations

from childsafe.alerts.escalation import escalates, escalation_text
from childsafe.alerts.processor import CAUTION, DANGER, LEVEL_NAMES, NORMAL
from childsafe.product import caregiver_action
from childsafe.web.labels import FOOD_NAMES, reason_vi

# key: keyboard shortcut. place: where the fake object is drawn ('hand' or 'mouth').
# reason: the English reason string the real alert processor emits for this case.
SCENES = {
    'knife_hand': dict(key='Q', level=DANGER, object='knife', name='Dao trên tay', place='hand',
                       reason='knife or scissors held in hand'),
    'scissors_hand': dict(key='W', level=DANGER, object='scissors', name='Kéo trên tay', place='hand',
                          reason='knife or scissors held in hand'),
    # Team choice for the demo: the food scene reads AN TOÀN (no beep, no phone). The real system
    # still raises CAUTION for food at the mouth; only this simulated scene differs.
    'food_mouth': dict(key='E', level=NORMAL, label='AN TOÀN', object='banana', name='Đồ ăn gần miệng',
                       place='mouth', reason='food near mouth', food='banana'),
    'unknown_mouth': dict(key='T', level=CAUTION, object='', name='Vật chưa rõ gần miệng', place='mouth',
                          reason='possible held object near mouth; localization uncertain'),
}

PHONE_TITLE = {DANGER: 'ChildSafe: NGUY HIỂM', CAUTION: 'ChildSafe: CHÚ Ý'}
PHONE_MIN_GAP_S = 5.   # presenter pressing keys quickly must not flood the phone


def scenes_for_page() -> dict:
    """Scene table for /api/info, with the Vietnamese texts real alerts show."""
    return {sid: dict(key=s['key'], level=s['level'], level_name=LEVEL_NAMES[s['level']],
                      label=s.get('label', ''), object=s['object'], name=s['name'], place=s['place'],
                      reason=reason_vi(s['reason']), food=FOOD_NAMES.get(s.get('food', ''), ''),
                      caregiver_action=caregiver_action(s['level'], 'observable', True),
                      escalates=s['level'] == CAUTION and escalates(s['reason']))
            for sid, s in SCENES.items()}


def phone_message(scene_id: str, clock: str, escalated_after_s: float = 0.) -> tuple[int, str, str]:
    """(level, title, body) for a simulated phone alert. KeyError for an unknown or NORMAL scene."""
    scene = SCENES[scene_id]
    if escalated_after_s:   # a lasting CAUTION, sent like a DANGER (alerts/escalation.py)
        return DANGER, PHONE_TITLE[DANGER], escalation_text(escalated_after_s, reason_vi(scene['reason']), clock)
    return scene['level'], PHONE_TITLE[scene['level']], f"{reason_vi(scene['reason'])} · {clock}"
