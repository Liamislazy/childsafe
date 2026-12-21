import math

import numpy as np

from childsafe.alerts.hazards import food_category
from childsafe.config import load_config
from childsafe.vision.detection import Detection
from test_web_runtime import runtime

CFG = load_config()
HELD = dict(object_present=True, frame_valid=True, source_ok=True, association_ambiguous=False)


def food(label='', conf=math.nan, obj_class='', class_conf=math.nan, status='uncertain', cfg=CFG):
    return food_category(dict(HELD, object_label=label, object_conf=conf), obj_class, class_conf, status, cfg)


def test_food_from_yolo_or_from_the_classifier_only_when_yolo_is_silent():
    assert food('banana', .7) == 'banana'
    assert food('banana', .3) == ''                                    # weak detection
    assert food('', obj_class='fruit', class_conf=.9, status='safe') == 'fruit'
    assert food('', obj_class='fruit', class_conf=.5, status='safe') == ''
    assert food('cell phone', .9, 'fruit', .95, 'safe') == ''          # a named non-food object wins
    assert food('banana', .9, status='unsafe') == ''                   # classifier says dangerous
    assert food_category(dict(HELD, object_present=False, object_label='banana', object_conf=.9),
                         '', math.nan, 'none', CFG) == ''
    off = load_config(); off['food']['enabled'] = False
    assert food('banana', .9, cfg=off) == ''


def run(label, frames=15):
    demo = runtime('other')        # crop classifier answers 'other' (uncertain), as for most real objects

    class Detector:
        ok = True
        def detect(self, rgb):
            mask = np.zeros(rgb.shape[:2], bool); mask[45:60, 65:80] = True
            return [Detection((0, 0, 160, 160), 'person', .99), Detection((65, 45, 80, 60), label, .99, mask)]
    demo.pipeline.detector = Detector()
    rgb = np.full((160, 160, 3), 140, np.uint8)
    for i in range(frames):
        _, _, out = demo.pipeline.process(rgb, i * .1)
    return out


def test_food_at_the_mouth_stays_caution_on_screen_but_not_for_the_phone():
    out = run('banana')
    person = out['persons'][0]
    assert out['level'] == 1 and person['eating'] and person['food'] == 'banana'
    assert out['reason'] == 'food near mouth'
    assert out['notify_level'] == 0 and out['feature_rows'][0]['eating']


def test_other_object_at_the_mouth_is_danger_and_reaches_the_phone():
    out = run('cell phone')         # rules.any_object_danger: any non-food object at the mouth
    person = out['persons'][0]
    assert out['level'] == 2 and not person['eating'] and person['food'] == ''
    assert out['notify_level'] == 2 and out['reason'] == 'non-food object near mouth'
