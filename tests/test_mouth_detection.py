"""Objects at the mouth when the landmark model finds no hand (a fist hides it, or nothing is held)."""
from types import SimpleNamespace

import numpy as np

from childsafe.config import load_config
from childsafe.pipeline import FramePipeline
from childsafe.vision.detection import Detection
from childsafe.vision.objects import object_at_mouth

PERSON = (0, 0, 160, 160)


def face():
    """Mouth at (60, 50), face width 80 (same layout as the other pipeline tests)."""
    f = np.zeros((478, 3))
    f[234, :2] = [20, 40]; f[454, :2] = [100, 40]
    f[[78, 13, 308, 14], :2] = [[50, 50], [60, 45], [70, 50], [60, 55]]
    f[[33, 133], :2] = [40, 30]; f[[362, 263], :2] = [80, 30]
    return f


class NoHands:
    def detect(self, rgb, t):
        return SimpleNamespace(t=t, width=rgb.shape[1], height=rgb.shape[0], face=face(), hands=[],
                               face_matrix=np.eye(4))

    def close(self):
        pass


def person(pid, box=PERSON):
    return SimpleNamespace(person_id=pid, box=box, ambiguous=False)


def test_object_touching_one_mouth_goes_to_that_person_only():
    lm = {1: NoHands().detect(np.zeros((160, 160, 3)), 0.)}
    near = Detection((55, 52, 75, 80), 'cell phone', .9)       # just below the mouth
    far = Detection((130, 130, 150, 150), 'cell phone', .9)
    huge = Detection((0, 0, 300, 300), 'tv', .9)               # wider than 2.5 face widths
    out = object_at_mouth([near, far, huge], [person(1)], lm)
    assert out == {1: [near]}
    two = {1: lm[1], 2: lm[1]}                                 # two mouths in the same place: nobody
    assert object_at_mouth([near], [person(1), person(2)], two) == {}


def run(cfg, frames=15):
    class Detector:
        ok = True
        def detect(self, rgb):
            mask = np.zeros(rgb.shape[:2], bool); mask[45:60, 65:80] = True
            return [Detection(PERSON, 'person', .99), Detection((65, 45, 80, 60), 'cell phone', .99, mask)]
    def classifier(*args):
        return dict(p_unsafe_raw=.01, p_unsafe_cal=.01, obj_conf=.99, obj_class='other', p_unknown_cal=.99, top3=[])
    cfg['quality']['min_sharpness'] = 0
    pipe = FramePipeline(cfg, None, detector=Detector(), landmark_factory=NoHands, classifier=classifier)
    try:
        rgb = np.full((160, 160, 3), 140, np.uint8)
        for i in range(frames):
            _, row, out = pipe.process(rgb, i * .1)
        return row, out
    finally:
        pipe.close()


def test_object_at_the_mouth_counts_when_no_hand_is_found():
    row, out = run(load_config())
    assert row['object_present'] and out['level'] == 2           # any non-food object at the mouth
    off = load_config(); off['quality']['mouth_claim'] = False
    row, out = run(off)
    assert not row['object_present'] and out['level'] == 0       # before: nobody owned the object


def test_zoomed_pass_runs_around_the_mouth_without_hands():
    seen = []

    class Det:
        ok, supports_roi = True, True
        def detect(self, rgb):
            seen.append(rgb.shape[:2])
            if rgb.shape[:2] == (480, 640):
                return [Detection((200, 100, 440, 470), 'person', .95)]
            return []

    class FarNoHands(NoHands):
        def detect(self, rgb, t):
            out = super().detect(rgb, t)
            out.face[:, :2] = out.face[:, :2] + [260, 120]       # mouth near (320, 170)
            return out

    cfg = load_config(); cfg['quality']['min_sharpness'] = 0; cfg['landmarks']['zoom'] = False
    pipe = FramePipeline(cfg, None, detector=Det(), landmark_factory=FarNoHands)
    try:
        pipe.process(np.full((480, 640, 3), 140, np.uint8), 0.)
        assert len(seen) == 2 and seen[1][0] == seen[1][1] == 200   # 2.5 face widths, square crop
    finally:
        pipe.close()
    seen.clear()
    cfg['detector']['roi_mouth_without_hand'] = False
    pipe = FramePipeline(cfg, None, detector=Det(), landmark_factory=FarNoHands)
    try:
        pipe.process(np.full((480, 640, 3), 140, np.uint8), 0.)
        assert len(seen) == 1
    finally:
        pipe.close()
