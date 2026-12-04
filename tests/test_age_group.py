import math

import numpy as np
import pytest

from childsafe.vision.age_group import ADULT, CHILD, UNKNOWN, AgeGroupEstimator
from test_web_runtime import runtime

H = 1000                       # frame height
STANDING = (400, 100, 600, 900)  # 800 px tall, 200 px wide, clear of both edges


def feed(est, box, face_width, n, **kw):
    for _ in range(n):
        out = est.update(box, face_width, H, **kw)
    return out


def test_small_head_for_the_body_is_adult_and_large_head_is_child():
    assert feed(AgeGroupEstimator(), STANDING, 64, 10)['age_group'] == ADULT    # ratio .08
    out = feed(AgeGroupEstimator(), STANDING, 120, 10)                          # ratio .15
    assert out['age_group'] == CHILD and math.isclose(out['face_body_ratio'], .15)
    assert feed(AgeGroupEstimator(), STANDING, 92, 10)['age_group'] == UNKNOWN  # .115: between


def test_no_decision_without_enough_full_upright_views():
    assert feed(AgeGroupEstimator(), STANDING, 64, 9)['age_group'] == UNKNOWN   # too few frames
    cropped = (400, 0, 600, 800)          # head cut by the top edge (close to the camera)
    sitting = (300, 400, 700, 900)        # wider than tall
    for box in (cropped, sitting):
        out = feed(AgeGroupEstimator(), box, 64, 30)
        assert out['age_group'] == UNKNOWN and out['age_samples'] == 0
    assert feed(AgeGroupEstimator(), STANDING, math.nan, 30)['age_group'] == UNKNOWN   # no face
    assert feed(AgeGroupEstimator(), STANDING, 64, 30, evidence_ok=False)['age_group'] == UNKNOWN


def test_group_is_kept_through_frames_without_evidence_and_cleared_by_reset():
    est = AgeGroupEstimator()
    feed(est, STANDING, 64, 10)
    assert feed(est, (400, 0, 600, 800), 64, 5)['age_group'] == ADULT
    est.reset()
    assert est.group == UNKNOWN and not est.ratios
    with pytest.raises(ValueError):
        AgeGroupEstimator(dict(adult_max_face_ratio=.2, child_min_face_ratio=.1))


def run(demo, frames=15):
    rgb = np.full((160, 160, 3), 140, np.uint8)
    for i in range(frames):
        _, _, out = demo.pipeline.process(rgb, i * .1)
    return out


def test_adult_with_knife_at_mouth_raises_no_alert_but_unknown_and_disabled_still_do(monkeypatch):
    assert run(runtime('unsafe'))['level'] == 2      # fixture box touches the frame edge: unknown

    def always_adult(self, box, face_width, frame_h, evidence_ok=True):
        self.group = ADULT
        return dict(age_group=ADULT, face_body_ratio=.08, age_samples=10)
    monkeypatch.setattr(AgeGroupEstimator, 'update', always_adult)
    out = run(runtime('unsafe'))
    assert out['level'] == 0 and out['reason'] == 'only adults in view' and out['observation'] == 'unobservable'
    person = out['persons'][0]
    assert person['ignored_adult'] and person['raw_level'] == 2 and person['level'] == 0
    assert out['feature_rows'][0]['age_group'] == ADULT and out['feature_rows'][0]['ignored_adult']

    demo = runtime('unsafe')
    demo.cfg['age_group']['enabled'] = False          # --no-age-filter
    out = run(demo)
    assert out['level'] == 2 and not out['persons'][0]['ignored_adult']
