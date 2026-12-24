"""Two people side by side: an object at one mouth belongs to that mouth, whoever's hand is near (quality.mouth_decides_owner)."""
from types import SimpleNamespace

import numpy as np
import pytest

from childsafe.config import load_config
from childsafe.pipeline import FramePipeline
from childsafe.vision.detection import Detection
from childsafe.vision.objects import assign_objects
from test_mouth_detection import face

LEFT, RIGHT = (0, 0, 160, 160), (160, 0, 320, 160)
SHIFT = np.array([160, 0, 0])


def hand(x, y):
    """A closed hand, 20 pixels wide."""
    points = np.zeros((21, 3))
    points[:, 0], points[:, 1] = x + np.linspace(-10, 10, 21), y
    return points




def people(object_label, box, helper_near=True, frames=8, decides=True):
    cfg = load_config()
    cfg['quality'].update(min_sharpness=0, mouth_decides_owner=decides)
    cfg['age_group']['enabled'] = False
    hands = {0: [hand(66, 66)], 1: [hand(84, 62)] if helper_near else [hand(250, 140)]}

    class Detector:
        ok = True

        def detect(self, rgb):
            mask = np.zeros(rgb.shape[:2], bool)
            mask[box[1]:box[3], box[0]:box[2]] = True
            return [Detection(LEFT, 'person', .99), Detection(RIGHT, 'person', .99), Detection(box, object_label, .9, mask)]
    pipe = FramePipeline(cfg, None, detector=Detector(), landmark_factory=lambda: SimpleNamespace(detect=None, close=lambda: None),
                         classifier=lambda *a: dict(p_unsafe_raw=.01, p_unsafe_cal=.01, obj_conf=.99, obj_class='other',
                                                    p_unknown_cal=.99, top3=[]))

    def find(rgb, visible, scene, early={}):
        for pid, _, (person_box, t, *_rest) in visible:
            side = int(person_box[0] >= 160)
            scene.people[pid] = SimpleNamespace(t=t, face_matrix=np.eye(4), face=face() + SHIFT * side, hands=[h.copy() for h in hands[side]], handedness=['Left'],
                                                width=320, height=160, scale=1., hand_roi_attempted=False, hand_roi_found=0, hand_roi_error='')
    pipe._find_landmarks = find
    try:
        for i in range(frames):
            scene, _, out = pipe.process(np.full((160, 320, 3), 140, np.uint8), i * .1)
        rows = sorted(out['feature_rows'], key=lambda f: f['person_x0'])
        level = {o['person_id']: o['level'] for o in out['persons']}
        return [(level[f['person_id']], f['object_label'], bool(f['association_ambiguous'])) for f in rows]
    finally:
        pipe.close()


AT_MOUTH, BETWEEN = (65, 45, 80, 60), (62, 100, 110, 130)


def test_an_object_at_the_childs_mouth_counts_with_a_parents_hand_beside_it():
    child, parent = people('cell phone', AT_MOUTH)
    assert child == (2, 'cell phone', False) and parent[:2] == (0, '')
    assert people('cell phone', AT_MOUTH, decides=False)[0][0] == 0          # what it was like before


def objects_near_both(label, **options):
    mine, theirs = SimpleNamespace(hands=[hand(66, 100)], face=None), SimpleNamespace(hands=[hand(100, 100)], face=None)
    both = [SimpleNamespace(person_id=i, box=b, ambiguous=False) for i, b in ((1, LEFT), (2, RIGHT))]
    thing = Detection(BETWEEN, label, .9)
    if options.get('at_mouth'):
        options['at_mouth'] = {id(thing): options['at_mouth']}
    out = assign_objects([thing], both, {1: mine, 2: theirs}, **options)
    return {pid: [d.label for d in objs] for pid, objs in out.owned.items()}, out.ambiguous


def test_a_table_between_two_people_does_not_stop_their_alerts_but_a_knife_does():
    sharp = {'knife'}
    assert objects_near_both('dining table', matters=sharp) == ({1: [], 2: []}, set())
    assert objects_near_both('knife', matters=sharp) == ({1: [], 2: []}, {1, 2})
    assert objects_near_both('dining table') == ({1: [], 2: []}, {1, 2})     # without the setting, as before


@pytest.mark.parametrize('mouth, owner', [(1, {1: ['knife'], 2: []}), (3, {1: [], 2: []})])
def test_only_somebody_with_a_hand_near_it_gets_it_by_mouth(mouth, owner):
    assert objects_near_both('knife', at_mouth=mouth, matters={'knife'})[0] == owner


def test_a_small_object_at_the_mouth_may_stick_out_of_the_persons_box():
    from childsafe.vision.objects import object_at_mouth
    head = [SimpleNamespace(person_id=1, box=(0, 0, 160, 60), ambiguous=False)]           # bent over a table: mouth at y 50
    marks = {1: SimpleNamespace(face=face(), hands=[])}
    fork, tray = Detection((55, 52, 75, 80), 'fork', .9), Detection((20, 52, 180, 80), 'cake', .9)
    assert object_at_mouth([fork, tray], head, marks) == {}
    assert object_at_mouth([fork, tray], head, marks, small_face_widths=1.5) == {1: [fork]}


def test_the_person_who_holds_the_box_comes_before_one_it_only_touches():
    from childsafe.vision.objects import object_at_mouth
    both = [SimpleNamespace(person_id=1, box=(0, 0, 160, 160), ambiguous=False),
            SimpleNamespace(person_id=2, box=(70, 0, 230, 160), ambiguous=False)]          # only a quarter of the brush
    marks = {1: SimpleNamespace(face=face(), hands=[]), 2: SimpleNamespace(face=face() + [15, 0, 0], hands=[])}
    brush = Detection((55, 52, 75, 80), 'toothbrush', .9)
    assert object_at_mouth([brush], both, marks, small_face_widths=1.5) == {1: [brush]}
