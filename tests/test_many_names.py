"""Finer names (vision/many_names.py): steady over time, and careful about what they may change."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from childsafe.alerts.hazards import food_category, named_harm, object_harm, pick_object
from childsafe.config import load_config
from childsafe.vision.detection import Detection
from childsafe.vision.many_names import ManyNames, evidence
from childsafe.vision.name_branch import NameBranch, Names, load_names, rest, trunk
from childsafe.vision.vocabulary import read

NAMES = list(read())
BOX, WHOLE = (100., 100., 160., 150.), (100, 100, 160, 150)


def scores(**top):
    s = np.zeros(len(NAMES), np.float32)
    for name, value in top.items():
        s[NAMES.index(name.replace('_', ' '))] = value
    return s


@pytest.fixture
def namer():
    seen = np.array([n != 'marble' for n in NAMES])
    clf = SimpleNamespace(names=Names(NAMES, seen, {'a.pt': [1., .7], 'b.pt': [1., 0.]}), batch_with_names=None)
    return ManyNames(clf, load_config(), 'a.pt')


def see(namer, t, s, label='cell phone', conf=.4, box=BOX):
    whole = tuple(int(v) for v in box)
    return namer([Detection(box, label, conf)], {whole: namer.reading(s, label, conf)}, t)[0]


def test_a_finer_name_leaves_yolos_name_to_the_rules(namer):
    d = see(namer, 0., scores(remote_control=14))
    assert (d.label, d.name) == ('cell phone', 'remote control') and d.name_conf > .9


def test_an_unsure_name_is_not_given(namer):
    assert see(namer, 0., scores()).name == ''


def test_one_odd_picture_does_not_change_the_name(namer):
    for i in range(5):
        see(namer, i * .1, scores(remote_control=14))
    assert see(namer, .5, scores(hairbrush=12)).name == 'remote control'


def test_a_picture_without_an_answer_keeps_the_name(namer):
    see(namer, 0., scores(remote_control=14))
    assert namer([Detection(BOX, 'cell phone', .4)], {}, .1)[0].name == 'remote control'
    assert namer([Detection(BOX, 'cell phone', .4)], {}, 9.)[0].name == ''


def test_a_name_without_photos_is_never_claimed(namer):
    assert see(namer, 0., scores(marble=30)).name != 'marble'


def test_yolos_name_counts_as_much_as_was_fitted_for_that_detector(namer):
    s = scores(cell_phone=8, remote_control=9)
    assert see(namer, 0., s, conf=.95).name == 'cell phone'
    namer.reset()
    namer.use_detector('b.pt')
    assert see(namer, 0., s, conf=.95).name == 'remote control'
    assert evidence(.1) < .01 < evidence(.5) < evidence(.9) and np.isfinite(evidence(1.))


def test_a_warning_about_a_knife_does_not_read_spoon(namer):
    assert see(namer, 0., scores(spoon=16), label='knife', conf=.5).name == ''


def test_soft_food_is_food_and_small_hard_food_is_not(namer):
    assert see(namer, 0., scores(bread=14)).kind == 'food'
    for hard in ('grape', 'peanut', 'candy'):
        namer.reset()
        assert see(namer, 0., scores(**{hard: 14})).kind != 'food'


def test_without_the_names_file_nothing_changes():
    d = Detection(BOX, 'cup', .8)
    for clf in (None, SimpleNamespace(names=None)):
        off = ManyNames(clf, load_config())
        assert not off.on and off([d], {}, 0.) == [d]


def test_kind_in_the_rules():
    cfg = load_config()
    f = dict(object_present=True, object_label='cell phone', object_conf=.4, object_kind='food', object_name='bread',
             object_face_widths=1.)
    assert named_harm('donut', .1, 1., cfg) == '' and named_harm('cell phone', .1, 1., cfg, kind='food') == 'food'
    assert named_harm('cup', .9, 1., cfg) == 'harmless' and named_harm('cup', .9, 1., cfg, kind='hazard') == ''
    assert named_harm('knife', .3, 1., cfg, kind='food') == ''               # a known hazard is never food
    for small in (.2, float('nan')):                                         # a peanut the network took for bread
        assert named_harm('cell phone', .1, small, cfg, kind='food') == ''
        assert food_category(dict(f, object_face_widths=small), 'other', .5, 'uncertain', cfg) == ''
    assert named_harm('bowl', .9, 1., cfg, kind='food') == 'harmless'        # rice in a bowl stays quiet
    assert named_harm('apple', .9, 1., cfg, kind='hazard') == 'food'         # what YOLO knows as food stays food
    assert food_category(f, 'other', .5, 'uncertain', cfg) == 'bread'
    assert food_category(f, 'knife', .9, 'unsafe', cfg) == ''                # nor is what the classifier calls dangerous
    assert object_harm(dict(f, object_label='cup', object_conf=.9, object_kind='hazard'), 'safe', cfg) == ''


def test_a_hazard_named_cup_goes_before_a_real_cup():
    cups = [Detection((0, 0, 50, 50), 'cup', .9), Detection((200, 0, 250, 50), 'cup', .9, kind='hazard')]
    assert pick_object(cups, [.1, .2], [1., 1.], load_config()) == 1


def test_the_branch_leaves_the_classifier_alone_and_belongs_to_it(tmp_path):
    import timm
    model = timm.create_model('mobilenetv3_large_100', num_classes=14).eval()
    arch, x = 'mobilenetv3_large_100', torch.rand(2, 3, 224, 224)
    with torch.no_grad():
        middle = trunk(model, arch, x)
        assert torch.allclose(rest(model, arch, middle)[0], model(x), atol=1e-4)
        branch = NameBranch.start_from(model, arch, 5).eval()
        file = tmp_path / 'names.pt'
        torch.save(dict(arch=arch, checkpoint='abc', names=list('abcde'), seen=torch.ones(5, dtype=torch.bool),
                        state=branch.state_dict()), file)
        names, again = load_names(file, model, arch, 'abc', 'cpu')
        assert names.names == list('abcde') and torch.allclose(again(middle), branch(middle), atol=1e-4)
        assert load_names(file, model, arch, 'another network', 'cpu') == (None, None)
