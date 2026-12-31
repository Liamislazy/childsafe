"""object_harm: which objects at the mouth raise nothing (a cup), only the screen (a bottle), or DANGER (the rest).
Synthetic features check the rule, not model recognition."""
import math
from pathlib import Path

import numpy as np
import pytest

from childsafe.alerts.escalation import escalates
from childsafe.alerts.hazards import named_harm, pick_object
from childsafe.alerts.processor import AlertProcessor
from childsafe.config import load_config
from childsafe.vision.detection import Detection
from childsafe.web.labels import QUIET_OBJECTS, reason_vi
from test_expanded_hazards import run            # replays every run and checks live == replay
from test_observation import f
from test_web_runtime import runtime

CFG = load_config()
RULE = CFG['object_harm']


def steps(rows):
    """rows: (label, score, crop class) every 0.1 s; an empty label means nothing is held."""
    proc, out = AlertProcessor(load_config()), []
    for i, (label, score, crop) in enumerate(rows):
        row = f(i * .1)
        row.update(object_present=bool(label), object_label=label, object_conf=score, mask_reliable=bool(label),
                   mask_temporally_stable=bool(label), proximity_evidence=bool(label))
        if not label:
            row.update(object_d_relative=math.nan, candidate_object_d_relative=math.nan)
        bad = crop == 'knife'
        out.append(proc.step(row, dict(obj_class=crop, obj_conf=.99, p_unknown_cal=.99 if crop == 'other' else 0.,
                                       p_unsafe_raw=.99 if bad else .01, p_unsafe_cal=.99 if bad else .01)))
    return out


def test_every_coco_name_has_one_group_and_the_known_dangers_have_none():
    import ultralytics
    from ultralytics.utils import YAML
    names = set(YAML.load(Path(ultralytics.__file__).parent / 'cfg/datasets/coco.yaml')['names'].values())
    groups = [RULE['harmless'], RULE['watch'], RULE['too_big'], CFG['food']['detector_labels']]
    listed = [name for group in groups for name in group]
    assert len(listed) == len(set(listed)) and set(listed) <= names
    for name in ('knife', 'scissors', 'fork', 'wine glass', 'toothbrush', 'cell phone', 'remote', 'mouse', 'sports ball', 'clock', 'vase'):
        assert name in names - set(listed)
    policy = CFG['hazard_policy']
    assert not set(listed) & (set(policy['mouth_hazards']) | set(policy['supplemental_hazards']))
    assert set(RULE['harmless'] + RULE['watch']) <= set(QUIET_OBJECTS)          # each has its Vietnamese wording


@pytest.mark.parametrize('label', RULE['harmless'])
def test_a_cup_at_the_mouth_raises_nothing(label):
    out = run(category=label)
    assert out['level'] == 0 and out['quiet'] == 'harmless' and 'không báo' in reason_vi(out['reason'])


@pytest.mark.parametrize('label', RULE['watch'])
def test_a_bottle_at_the_mouth_stays_on_the_screen(label):
    out = run(category=label)
    assert out['level'] == 1 and out['quiet'] == 'watch' and not escalates(out['reason'])
    assert reason_vi(out['reason']) == QUIET_OBJECTS[label]


def test_wine_glass_at_mouth_raises_danger():
    out = run(category='wine glass')
    assert out['level'] == 2 and out['quiet'] == ''


def test_furniture_and_vehicles_count_as_dangerous_only_when_toy_sized():
    assert run(category='car', object_face_widths=4.)['level'] == 0
    assert run(category='car', object_face_widths=.8)['level'] == 2             # a toy car
    assert run(category='car')['level'] == 2                                    # size not measured: warn


def test_the_classifier_can_still_say_that_a_cup_is_a_knife():
    assert steps([('cup', .6, 'knife')] * 12)[-1]['level'] == 2
    assert steps([('spoon', .9, 'knife')] * 12)[-1]['level'] == 2


def test_a_name_nobody_is_sure_of_is_not_harmless():
    assert run(category='cup', score=.4)['level'] >= 1
    assert named_harm('cup', math.nan, 1., CFG) == '' and named_harm('', .9, 1., CFG) == ''


@pytest.mark.parametrize('label', ['cup', 'banana', 'bottle'])
def test_one_doubtful_frame_after_seconds_at_the_mouth_is_no_danger(label):
    sure = [(label, .8, 'other')] * 20
    calm = steps(sure)[-1]['level']
    assert {o['level'] for o in steps(sure + [(label, .45, 'other')] * 12)[20:]} == {calm}     # the score wobbles
    after = steps(sure + [(label, .8, 'knife')] * 3 + sure)[20:]                                # one wrong crop
    assert max(o['level'] for o in after) == 1 and after[-1]['level'] == calm
    assert steps(sure + [(label, .8, 'knife')] * 8)[-1]['level'] == 2                           # it stays doubtful


def test_the_moment_after_a_meal_or_a_bottle_does_not_reach_the_phone():
    for label in ('bottle', 'banana'):
        out = steps([(label, .8, 'other')] * 10 + [('', math.nan, 'other')] * 5)
        assert out[10]['level'] == 1
        assert all(o['eating'] or o['quiet'] for o in out[2:] if o['level'])


def test_a_knife_in_the_hand_is_danger_while_the_child_drinks():
    out = run(category='cup', held_sharp_label='knife', held_sharp_confident=True)
    assert out['level'] == 2 and out['quiet'] == ''


def D(label, conf, x=0):
    return Detection((x, 0, x + 20, 20), label, conf)


def test_a_cup_never_hides_another_object_at_the_mouth():
    pick = lambda objects, distances, current=None: objects[pick_object(objects, distances, [1.] * len(objects), CFG, current)].label
    assert pick([D('cup', .9), D('remote', .7, 50)], [.05, .3]) == 'remote'
    assert pick([D('cup', .9), D('bottle', .7, 50)], [.05, .3]) == 'bottle'
    assert pick([D('cup', .9), D('remote', .7, 50)], [.05, .8]) == 'cup'                # not at the mouth
    assert pick([D('cup', .9), D('remote', .7, 50)], [.05, .4]) == 'cup'
    assert pick([D('cup', .9), D('remote', .7, 50)], [.05, .4], lambda d: d.label == 'remote') == 'remote'
    assert pick([D('cup', .9), D('vase', .4)], [.05, .04]) == 'cup'                     # a second name for the same thing
    assert pick([D('spoon', .9), D('fork', .4)], [.05, .05]) == 'fork'                  # unless it is a dangerous one
    assert pick([D('cup', .9), D('remote', .7, 50)], [math.nan, .9]) == 'remote'


def through_the_camera(*labels):
    demo = runtime('other')

    class Detector:
        ok = True
        def detect(self, rgb):
            found = [Detection((0, 0, 160, 160), 'person', .99)]
            for i, label in enumerate(labels):
                mask = np.zeros(rgb.shape[:2], bool); mask[45:60, 65 + 16 * i:80 + 16 * i] = True
                found.append(Detection((65 + 16 * i, 45, 80 + 16 * i, 60), label, .99, mask))
            return found
    demo.pipeline.detector = Detector()
    for i in range(15):
        _, scene, out = demo.pipeline.process(np.full((160, 160, 3), 140, np.uint8), i * .1)
    return out


def test_whole_pipeline_cup_bottle_and_a_remote_beside_a_cup():
    cup, bottle, both = through_the_camera('cup'), through_the_camera('bottle'), through_the_camera('cup', 'remote')
    assert cup['level'] == cup['notify_level'] == 0 and cup['feature_rows'][0]['object_harm'] == 'harmless'
    assert cup['feature_rows'][0]['object_face_widths'] > 0
    assert bottle['level'] == 1 and bottle['notify_level'] == 0 and bottle['notify_reason'] == ''
    assert both['level'] == both['notify_level'] == 2


def test_wording_of_several_people_is_translated():
    assert reason_vi('cup at the mouth; no alert; knife or scissors held in hand') == (
        QUIET_OBJECTS['cup'] + '; Đang cầm dao hoặc kéo trên tay')
    assert reason_vi('hand near face; no localized object evidence; food near mouth').count('; ') == 2
    assert reason_vi('something new') == 'something new' and reason_vi('') == ''
    assert escalates('bottle at the mouth; screen only; knife or scissors held in hand')
