"""A held object's YOLO score swings around min_mask_conf; quality.mask_conf_hold keeps it reliable."""
import math

import numpy as np

from childsafe.vision.detection import Detection
from childsafe.vision.objects import MaskEvidence

MASK = np.zeros((100, 100), bool); MASK[40:60, 40:60] = True


def prox(conf, hold_cfg):
    reliable = conf >= .6
    return dict(mask_reliable=reliable, proximity_evidence=reliable, mask_geometry_ok=True,
                object_d_px=4. if reliable else math.nan, object_d_relative=.05 if reliable else math.nan,
                candidate_object_d_relative=.05, candidate_object_d_px=4., candidate_localization='mask')


def run(scores, hold):
    ev = MaskEvidence({'mask_conf_hold': hold, 'mask_stability_s': .1}, .25)
    out = []
    for i, c in enumerate(scores):
        obj = Detection((40, 40, 60, 60), 'cell phone', c, MASK)
        out.append(ev.apply(obj, i * .2, prox(c, hold)))
    return out


def test_same_object_keeps_reliable_mask_through_a_dip():
    scores = [.8, .5, .55, .7, .5]
    held = run(scores, .45)
    assert all(r['mask_reliable'] for r in held)
    assert [r['mask_temporally_stable'] for r in held] == [False, True, True, True, True]
    assert held[1]['proximity_evidence'] and held[1]['object_d_relative'] == .05
    off = run(scores, None)                                    # without hysteresis: flickers
    assert [r['mask_temporally_stable'] for r in off] == [False, False, False, False, False]


def test_hold_never_starts_an_object_and_has_a_floor():
    assert not any(r['mask_reliable'] for r in run([.5, .55, .5], .45))     # never reached 0.6
    low = run([.8, .4, .5], .45)                                            # 0.4 < hold breaks it
    assert [r['mask_reliable'] for r in low] == [True, False, False]
