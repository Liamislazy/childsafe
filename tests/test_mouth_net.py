"""The mouth network is an extra sign: two frames give a yellow warning, never a red one."""
import math

import numpy as np
import pytest

from childsafe.alerts.processor import AlertProcessor, CAUTION, NORMAL
from childsafe.config import load_config
from childsafe.vision.mouth_net import MouthNet, mouth_square
from childsafe.web.labels import REASONS
from test_observation import f

REASON = 'something that is not food at the mouth; not identified'


def bare(t, other=.95, food=.02, **kw):
    """A visible mouth, no object boxed by YOLO."""
    row = f(t, **kw)
    row.update(object_present=False, proximity_evidence=False, object_label='', object_d_relative=math.nan,
               candidate_object_d_relative=math.nan, d_face_width=2., mouth_net_other=other, mouth_net_food=food)
    return row


def play(rows, cfg=None):
    proc = AlertProcessor(cfg or load_config())
    return [proc.step(r) for r in rows]


def test_two_frames_warn_yellow_and_never_red():
    out = play([bare(i * .1) for i in range(40)])
    assert out[0]['level'] == NORMAL                       # one odd frame warns of nothing
    assert all(o['level'] == CAUTION and o['reason'] == REASON for o in out[1:])
    assert not any(o['end_reason'] for o in out)           # one lasting event, not one per frame


@pytest.mark.parametrize('other,food', [(.3, .1), (.1, .85), (math.nan, math.nan)])
def test_unsure_food_or_silent_network_says_nothing(other, food):
    assert all(o['level'] == NORMAL for o in play([bare(i * .1, other, food) for i in range(10)]))


def test_frames_far_apart_do_not_count_together():
    assert all(o['level'] == NORMAL for o in play([bare(i * 1.5) for i in range(5)]))


def test_hidden_mouth_and_unclear_person_are_not_judged():
    assert all(o['reason'] != REASON for o in play([dict(bare(i * .1), mouth_visible=False) for i in range(6)]))
    assert all(o['reason'] != REASON for o in play([dict(bare(i * .1), association_ambiguous=True) for i in range(6)]))


def test_without_the_setting_the_rule_is_off():
    cfg = load_config()
    del cfg['rules']['mouth_net_min']
    assert all(o['level'] == NORMAL for o in play([bare(i * .1) for i in range(10)], cfg))


def test_reason_has_vietnamese_words():
    assert REASON in REASONS


def test_missing_weights_leave_the_app_working():
    net = MouthNet({'mouth_net': {'enabled': True, 'file': 'models/not_there.pt'}})
    assert not net.ready and net.error
    assert not MouthNet({}).ready


def test_crop_is_centred_on_the_mouth_at_one_face_size():
    for fw in (40, 200):
        picture = np.zeros((900, 1200, 3), np.uint8)
        r = fw // 10
        picture[450 - r:450 + r, 700 - r:700 + r] = 255
        crop = mouth_square(picture, (700., 450.), float(fw))
        ys, xs = np.nonzero(crop[:, :, 0] > 127)
        assert crop.shape == (160, 160, 3)
        assert abs(xs.mean() - 79.5) < 1.5 and abs(ys.mean() - 79.5) < 1.5
        assert np.ptp(xs) + 1 == pytest.approx(160 / 2.5 * .2, abs=2)      # the same size whatever the distance


def test_warm_up_switches_a_broken_network_off():
    net = MouthNet({})
    net.warm_up()                       # nothing loaded: nothing to do
    net.net = object()                  # not a network
    net.warm_up()
    assert not net.ready and net.error
