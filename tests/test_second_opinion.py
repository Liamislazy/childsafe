"""Weak YOLO boxes count only when the crop classifier agrees (vision/second_opinion.py)."""
import numpy as np
import pytest
import torch

from childsafe.vision.detection import Detection
from childsafe.vision.object_classifier import ObjectClassifier
from childsafe.vision.second_opinion import SecondOpinion, joint_confidence

CLASSES = ['fork', 'knife', 'other', 'scissors', 'toy']
CFG = {'detector': {'object_min_conf': .35,
                    'second_opinion': {'enabled': True, 'min_joint': .5, 'max_boxes': 3}},
       'rules': {'held_sharp_min_conf': .6}}
FRAME = np.zeros((200, 300, 3), np.uint8)


class FakeClassifier:
    classes = CLASSES

    def __init__(self, answers):
        self.answers, self.asked = answers, []
        self.second_opinion = {'m.pt': {'weights': [0., .5, .5, 1.], 'sure_joint': .9},
                               's.pt': {'weights': [-1., .5, .5, 1.], 'sure_joint': .8}}

    def batch(self, rgb, boxes):
        self.asked += boxes
        return np.array([self.answers[b[0]] for b in boxes])


def sure(name, p=.97):
    return [p if c == name else (1 - p) / 4 for c in CLASSES]


def box(x, label, conf):
    return Detection((x, 10., x + 40., 60.), label, conf)


def look(objects, answers, **kw):
    clf = FakeClassifier(answers)
    return SecondOpinion(clf, CFG)(FRAME, objects, {}, **kw), clf


def test_weak_box_stays_only_when_the_classifier_sees_something_sharp():
    out, _ = look([box(10, 'knife', .15), box(100, 'knife', .15)], {10: sure('knife'), 100: sure('other')})
    assert [d.box[0] for d in out] == [10] and out[0].confidence >= .35


def test_wrong_name_of_a_weak_box_is_corrected():
    out, _ = look([box(10, 'pen', .2)], {10: sure('scissors', .995)})
    assert out[0].label == 'scissors'


def test_confident_boxes_are_never_lowered_renamed_or_removed():
    objects = [box(10, 'knife', .8), box(100, 'cell phone', .9), box(200, 'knife', .4)]
    out, clf = look(objects, {10: sure('toy'), 100: sure('knife', .999), 200: sure('toy')})
    assert out == objects                       # the detector's own boxes from object_min_conf up are kept as they were
    assert [b[0] for b in clf.asked] == [100, 200]        # a sharp object YOLO is sure of needs no question


def test_agreement_raises_confidence_on_yolos_scale_but_never_lowers_it():
    out, _ = look([box(10, 'knife', .45)], {10: sure('knife')})
    assert float(joint_confidence(.45, True, .985, [0., .5, .5, 1.])) > .9
    assert out[0].label == 'knife' and .6 < out[0].confidence < 1          # above sure_joint: as good as YOLO's own 0.6
    out, _ = look([box(10, 'knife', .15)], {10: sure('knife', .6)})
    assert .35 <= out[0].confidence < .6                                   # probable, not certain
    out, _ = look([box(10, 'knife', .59)], {10: sure('knife', .3)})
    assert out[0].confidence == .59


def test_only_a_few_boxes_are_asked_and_the_rest_fall_back_to_yolo():
    objects = [box(x, 'knife', .2) for x in range(0, 250, 50)]
    out, clf = look(objects, {x: sure('knife') for x in range(0, 250, 50)})
    assert len(clf.asked) == 3 and len(out) == 3


def test_several_weak_boxes_on_one_object_are_one_question():
    knife = lambda label, conf: Detection((10., 10., 50., 60.), label, conf)
    out, clf = look([knife('toothbrush', .3), knife('knife', .12), knife('fork', .2)], {10: sure('knife')})
    assert len(clf.asked) == 1 and len(out) == 1 and out[0].label == 'fork'     # both are sharp: the name does not matter here
    out, clf = look([knife('cell phone', .9), knife('knife', .12)], {10: sure('knife', .999)})
    assert [d.label for d in out] == ['cell phone']


def test_a_slow_computer_asks_about_fewer_boxes():
    import time
    objects = [box(x, 'knife', .2) for x in range(0, 250, 50)]
    clf = FakeClassifier({x: sure('knife') for x in range(0, 250, 50)})
    quick = clf.batch
    clf.batch = lambda rgb, boxes: (time.sleep(.02 * len(boxes)), quick(rgb, boxes))[1]
    look_again = SecondOpinion(clf, CFG)
    look_again(FRAME, objects, {})
    assert len(clf.asked) == 3                             # speed not known yet
    look_again.reuse_s = 0.
    look_again(FRAME, objects, {})
    assert len(clf.asked) == 4                             # 20 ms a box, 25 ms allowed


def test_no_time_or_no_settings_means_yolo_alone():
    objects = [box(10, 'knife', .2), box(100, 'knife', .5)]
    out, clf = look(objects, {}, deadline=1., clock=lambda: 2.)
    assert out == objects[1:] and not clf.asked
    assert not SecondOpinion(None, CFG).ready
    assert not SecondOpinion(FakeClassifier({}), {'detector': {}}).ready


def test_the_weights_come_with_the_classifier():
    cfg = {'detector': {'second_opinion': {'enabled': True}}}
    clf = FakeClassifier({})
    assert SecondOpinion(clf, cfg).ready
    assert SecondOpinion(clf, cfg, 's.pt').sure_joint == .8
    assert SecondOpinion(clf, cfg, 'other.pt').sure_joint == .9
    clf.second_opinion = None                              # e.g. an older network: YOLO alone, as before
    assert not SecondOpinion(clf, cfg).ready


def test_in_context_keeps_the_object_bright_and_shows_its_surroundings():
    from childsafe.data.everyday import in_context
    frame = np.full((100, 200, 3), 200, np.uint8)
    out = in_context(frame, (50, 45, 150, 55))
    assert out.shape == (125, 125, 3)
    assert (out[62, 20:100] == 200).all()                     # the box itself, unchanged
    assert out[30, 60, 0] == 90                               # around it: there, but darker
    assert tuple(out[2, 60]) == (55, 52, 46)                  # beyond the frame: dark grey


def test_answers_are_kept_for_the_held_object_of_the_same_frame_only():
    clf = FakeClassifier({10: sure('knife')})
    second = SecondOpinion(clf, CFG)
    second(FRAME, [box(10, 'knife', .45)], {})
    (asked, p), = second.answers.items()
    assert all(isinstance(v, int) for v in asked) and p.shape == (len(CLASSES),)
    second(FRAME, [box(60, 'knife', .9)], {})              # sure enough: nothing asked
    assert second.answers == {}


def test_an_answer_is_used_again_for_a_while_unless_the_box_moves():
    clf = FakeClassifier({10: sure('knife'), 40: sure('fork')})
    second = SecondOpinion(clf, CFG)
    for _ in range(3):
        out = second(FRAME, [box(10, 'knife', .2)], {})
        assert out[0].label == 'knife' and out[0].confidence > .35
    assert len(clf.asked) == 1
    second(FRAME, [box(40, 'fork', .2)], {})
    assert len(clf.asked) == 2
    second.reuse_s = 0.                                    # too old by now
    second(FRAME, [box(40, 'fork', .2)], {})
    assert len(clf.asked) == 3


def test_one_slow_answer_does_not_switch_the_second_look_off_for_good():
    clf = FakeClassifier({40: sure('knife')})
    second = SecondOpinion(clf, CFG)
    second.per_call_s = 2.                                 # e.g. the first one, while the graphics card woke up
    for tries in range(60):
        if second(FRAME, [box(40, 'fork', .2)], {}, 1., lambda: .9):
            break
    assert clf.asked and 0 < tries < 30
    clf.asked.clear()                                      # no time now, but the answer from a moment ago still counts
    assert second(FRAME, [box(40, 'fork', .2)], {}, 1., lambda: 2.)[0].confidence > .35 and not clf.asked


def checkpoint(tmp_path, preprocessing):
    import timm
    from childsafe.classifier.models import save_checkpoint
    torch.manual_seed(0)
    model = timm.create_model('mobilenetv3_small_050', num_classes=4)
    names = ['fork', 'knife', 'other', 'spoon']
    save_checkpoint(tmp_path / 'net.pt', model, 'mobilenetv3_small_050', names,
                    dict(fork='unsafe', knife='unsafe', other='safe', spoon='safe'), 64, preprocessing=preprocessing)
    return ObjectClassifier(str(tmp_path / 'net.pt'))


@pytest.mark.parametrize('preprocessing', ['letterbox', 'context'])
def test_one_box_a_batch_and_the_fast_copy_agree(tmp_path, preprocessing):
    clf = checkpoint(tmp_path, preprocessing)
    frame = np.random.default_rng(0).integers(0, 256, (120, 160, 3), np.uint8)
    boxes = [(10, 10, 60, 40), (50, 30, 90, 110), (100, 5, 160, 60)]
    alone = np.stack([clf.probabilities(frame, b) for b in boxes])
    assert np.allclose(alone, clf.batch(frame, boxes), atol=1e-4)
    assert clf.speed_up() is clf                                      # does nothing without an NVIDIA GPU
    assert np.allclose(alone, clf.batch(frame, boxes), atol=.02)
    assert clf(frame, boxes[0])['obj_class'] in clf.classes
