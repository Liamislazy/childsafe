"""One object keeps one name (vision/names.py) and keeps its time at the mouth when YOLO renames it."""
import copy

import pytest
import yaml

from childsafe.vision.detection import Detection
from childsafe.vision.names import UNCLEAR, SteadyNames
from childsafe.vision.objects import same_object

CFG = yaml.safe_load(open('configs/default.yaml', encoding='utf-8'))
HERE, THERE = (100, 100, 300, 260), (600, 100, 800, 260)


def run(*names, box=HERE, step=.16, cfg=CFG):
    """Final names of one object that YOLO calls (name, score) in picture after picture."""
    steady = SteadyNames(cfg)
    return [steady([Detection(box, n, c)], i * step)[0].label for i, (n, c) in enumerate(names)]


def test_one_odd_name_does_not_rename_a_phone():
    assert run(('cell phone', .6), ('cell phone', .7), ('donut', .43), ('cell phone', .57)) == ['cell phone'] * 4


def test_a_name_yolo_can_hardly_know_is_never_shown():
    assert run(('hair drier', .87), ('hair drier', .82)) == [UNCLEAR] * 2
    assert run(('hair drier', .87), ('cell phone', .42), ('hair drier', .82)) == [UNCLEAR, 'cell phone', 'cell phone']


@pytest.mark.parametrize('name', ['knife', 'fork', 'scissors', 'pen'])
def test_a_known_hazard_is_named_at_once(name):
    assert run(*[('cell phone', .9)] * 6, (name, .36))[-1] == name
    assert run(*[('cup', .9)] * 6, (name, .36))[-1] == name


def test_an_object_that_alerts_is_not_held_back_by_a_quiet_past():
    assert run(*[('cup', .9)] * 6, ('cell phone', .4))[-1] == 'cell phone'


def test_a_quiet_name_needs_more_than_one_picture_against_a_phone():
    names = run(*[('cell phone', .7)] * 3, *[('cup', .7)] * 5)
    assert names[3] == 'cell phone' and names[-1] == 'cup'


def test_a_doubtful_name_does_not_hold_back_a_cup():
    assert run(*[('hair drier', .8)] * 5, ('cup', .6))[-1] == 'cup'


def test_a_spoon_that_replaces_a_knife_is_a_spoon():
    assert run(*[('knife', .8)] * 3, ('spoon', .5))[-1] == 'spoon'


def test_names_stay_with_their_own_object():
    steady = SteadyNames(CFG)
    for i in range(3):
        steady([Detection(HERE, 'cell phone', .7), Detection(THERE, 'cup', .7)], i * .16)
    here, there = steady([Detection(HERE, 'donut', .4), Detection(THERE, 'cup', .7)], .48)
    assert (here.label, there.label) == ('cell phone', 'cup')
    assert here.confidence == .4 and here.box == HERE


def test_after_a_long_gap_or_a_reset_the_past_is_gone():
    steady = SteadyNames(CFG)
    steady([Detection(HERE, 'cell phone', .9)], 0.)
    assert steady([Detection(HERE, 'donut', .4)], 1.)[0].label == 'donut'
    steady([Detection(HERE, 'cell phone', .9)], 1.1)
    steady.reset()
    assert steady([Detection(HERE, 'donut', .4)], 1.2)[0].label == 'donut'


def test_two_boxes_on_one_object_get_one_name():
    steady = SteadyNames(CFG)
    near = (102, 101, 301, 262)
    labels = [d.label for d in steady([Detection(HERE, 'cell phone', .57), Detection(near, 'remote', .39)], 0.)]
    assert labels == ['cell phone', 'cell phone']


def test_switched_off_changes_nothing():
    cfg = copy.deepcopy(CFG)
    cfg['detector']['steady_names']['enabled'] = False
    assert run(('hair drier', .8), ('donut', .4), cfg=cfg) == ['hair drier', 'donut']


def test_the_same_place_is_the_same_object_unless_the_name_decides_the_level():
    decisive = SteadyNames(CFG).may_rename
    moved = (110, 105, 312, 268)
    assert same_object(HERE, 'cell phone', Detection(moved, 'pen', .5), decisive)
    assert not same_object(HERE, 'cup', Detection(moved, 'cell phone', .5), decisive)
    assert not same_object(HERE, 'knife', Detection(moved, 'cell phone', .5), decisive)
    assert not same_object(HERE, 'cell phone', Detection(THERE, 'pen', .5), decisive)
    assert not same_object(HERE, 'cell phone', Detection(moved, 'pen', .5))          # without the list: names decide


def test_unclear_objects_alert_like_any_unnamed_object():
    from childsafe.alerts.hazards import named_harm
    from childsafe.web.labels import shown_name
    assert named_harm(UNCLEAR, .9, 1., CFG) == ''
    assert shown_name(UNCLEAR) == 'vật chưa rõ' and shown_name('cell phone') == 'cell phone'


def frames_to_danger(names, steady=True):
    """How many pictures a phone at the mouth needs to reach DANGER when YOLO calls it these names, over and over."""
    import numpy as np
    from childsafe.config import load_config
    from childsafe.pipeline import FramePipeline
    from test_mouth_detection import PERSON, NoHands
    calls = iter(range(1000))

    class Detector:
        ok = True
        def detect(self, rgb):
            mask = np.zeros(rgb.shape[:2], bool); mask[45:60, 65:80] = True
            name = names[next(calls) % len(names)]
            return [Detection(PERSON, 'person', .99), Detection((65, 45, 80, 60), name, .7, mask)]
    cfg = load_config()
    cfg['quality']['min_sharpness'] = 0
    cfg['detector']['steady_names']['enabled'] = steady
    pipe = FramePipeline(cfg, None, detector=Detector(), landmark_factory=NoHands, classifier=lambda *a: dict(
        p_unsafe_raw=.01, p_unsafe_cal=.01, obj_conf=.99, obj_class='other', p_unknown_cal=.99, top3=[]))
    try:
        for i in range(30):
            _, _, out = pipe.process(np.full((160, 160, 3), 140, np.uint8), i * .15)
            if out['level'] == 2:
                return i + 1
        return None
    finally:
        pipe.close()


def test_renaming_does_not_restart_the_count_at_the_mouth():
    always = frames_to_danger(['cell phone'])
    assert always is not None
    for names in (['cell phone', 'pen'], ['cell phone', 'cell phone', 'donut'], ['hair drier', 'cell phone', 'baseball glove']):
        assert frames_to_danger(names) == always, names
        assert frames_to_danger(names, steady=False) != always, names       # what went wrong on 23/12/2026


def test_a_cup_still_raises_nothing():
    assert frames_to_danger(['cup']) is None
