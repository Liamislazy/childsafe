import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from childsafe.classifier.memory import MemoryClassifier, ObjectMemory, blend, with_memory
from childsafe.vision.object_classifier import ObjectClassifier, square_crop

ROOT = Path(__file__).resolve().parents[1]


class Network:
    """A stand-in for ObjectClassifier whose answer and features are set by the test."""
    classes, temperature, checksum = ['fruit', 'knife', 'spoon'], 1., 'net'
    unsafe, unknown = np.array([False, True, False]), np.zeros(3, bool)

    def __init__(self, p, features):
        self.p, self.features = np.array([p]), np.array([features], np.float32)

    def logits_and_features(self, rgb, box=None):
        return np.log(self.p), self.features


def memory(**changes):
    values = dict(features=[[1, 0, 0], [.9, .1, 0], [0, 1, 0], [0, .9, .1], [0, 0, 1], [.1, 0, .9]],
                  labels=['knife', 'knife', 'spoon', 'spoon', 'coin', 'coin'],
                  unsafe={'knife': True, 'spoon': False, 'coin': True}, checkpoint='net')
    return ObjectMemory(**{**values, **changes})


def test_square_crop_keeps_the_whole_long_object():
    rgb = np.zeros((100, 300, 3), np.uint8)
    rgb[40:50, 20:30], rgb[40:50, 270:280] = 255, 200               # both ends of a long object
    out = np.asarray(square_crop(rgb, (20, 40, 280, 50)))
    assert out.shape == (260, 260, 3)
    assert (out == 255).any() and (out == 200).all(-1).any()


def test_a_familiar_object_overrules_the_network_and_new_objects_get_a_name():
    out = MemoryClassifier(Network([.1, .1, .8], [1, 0, 0]), memory())(None)
    assert out['obj_class'] == 'knife' and out['p_unsafe_cal'] > .8
    clf = MemoryClassifier(Network([.1, .1, .8], [0, 0, 1]), memory())
    out = clf(None)
    assert out['obj_class'] == 'coin' and out['p_unsafe_cal'] > .8
    assert clf.classes == ['fruit', 'knife', 'spoon', 'coin'] and clf.unsafe.tolist() == [False, True, False, True]
    assert clf.probabilities(None).sum() == pytest.approx(1)


def test_an_unfamiliar_object_keeps_more_of_the_networks_answer():
    m = memory()
    near, far = (m.compare([v])[1][0] for v in ([1, 0, 0], [-1, -1, -1]))
    assert near > .9 and far < .1


def test_confident_food_is_left_alone_until_the_memory_knows_food():
    fruit = Network([.9, .05, .05], [1, 0, 0])
    assert MemoryClassifier(fruit, memory(), food=['fruit'])(None)['obj_class'] == 'fruit'
    assert MemoryClassifier(Network([.7, .2, .1], [1, 0, 0]), memory(), food=['fruit'])(None)['obj_class'] == 'knife'
    taught = memory(labels=['knife', 'knife', 'fruit', 'fruit', 'coin', 'coin'],
                    unsafe={'knife': True, 'fruit': False, 'coin': True})
    assert MemoryClassifier(fruit, taught, food=['fruit'])(None)['obj_class'] == 'knife'


def test_every_object_counts_equally_however_many_photos_it_has():
    m = ObjectMemory([[1, 0]] * 9 + [[0, 1]], ['a'] * 9 + ['b'], {'a': False, 'b': False}, 'net', dict(center=False))
    votes, _ = m.compare([[1, 1]])
    assert votes[0] == pytest.approx([.5, .5], abs=1e-3)


def test_saved_memory_is_the_same_and_wrong_ones_are_refused(tmp_path, capsys):
    m, file = memory(), tmp_path / 'memory.npz'
    m.save(file)
    again = ObjectMemory.load(file)
    assert again.labels == m.labels and again.unsafe == m.unsafe and again.settings == m.settings
    assert np.array_equal(again.features, m.features)
    net, cfg = Network([.1, .1, .8], [1, 0, 0]), dict(object_memory=dict(file=str(file)))
    helped = with_memory(net, cfg)
    assert isinstance(helped, MemoryClassifier) and len(helped.memory_sha256) == 64
    assert with_memory(net, {}) is net and with_memory(net, dict(object_memory=dict(file='missing.npz'))) is net
    net.second_opinion = {'m.pt': {}}                       # learned from everyday photos: worse with a memory
    assert with_memory(net, cfg) is net and 'does worse' in capsys.readouterr().out
    cfg['object_memory']['with_everyday_networks'] = True
    assert isinstance(with_memory(net, cfg), MemoryClassifier)
    net.second_opinion = None
    memory(checkpoint='other').save(file)
    assert with_memory(net, cfg) is net and 'another network' in capsys.readouterr().out
    for broken in (b'broken', b'PK\x03\x04 cut short'):
        file.write_bytes(broken)
        assert with_memory(net, cfg) is net
    with pytest.raises(ValueError, match='dangerous'):
        MemoryClassifier(net, memory(unsafe={'knife': False, 'spoon': False, 'coin': True}))
    with pytest.raises(ValueError):
        memory(labels=['knife'])
    with pytest.raises(ValueError, match='two kinds'):
        memory(labels=['knife'] * 6)
    with pytest.raises(ValueError):
        memory(features=np.full((6, 3), np.nan))


def test_photos_to_memory_to_app_classifier(tmp_path):
    from childsafe.classifier.models import create_model, save_checkpoint
    from childsafe.config import load_config
    from childsafe.data.example_photos import photo_crops
    spec = importlib.util.spec_from_file_location('build_memory', ROOT / 'scripts/build_memory.py')
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    torch.manual_seed(0)
    names = {'knife': 'unsafe', 'fruit': 'safe'}
    save_checkpoint(tmp_path / 'net.pt', create_model('mobilenetv3_large_100', 2, False), 'mobilenetv3_large_100',
                    list(names), names, 224)
    clf = ObjectClassifier(str(tmp_path / 'net.pt'), 'cpu')
    rng = np.random.default_rng(0)
    looks = {'knife': (230, 30, 30), 'coin': (30, 30, 230)}
    for name, colour in looks.items():
        (tmp_path / 'photos' / name).mkdir(parents=True)
        for i in range(3):
            noise = rng.integers(0, 25, (60, 90, 3))
            Image.fromarray((np.array(colour) + noise).astype(np.uint8)).save(tmp_path / 'photos' / name / f'{i}.png')
    cfg = load_config()
    cfg['object_memory']['file'] = str(tmp_path / 'memory.npz')
    m, count = script.build(clf, photo_crops(tmp_path / 'photos'), cfg, per_object=2, min_photos=2)
    assert count == {'knife': 2, 'coin': 2} and m.unsafe == {'knife': True, 'coin': True}
    with pytest.raises(SystemExit):
        script.build(clf, photo_crops(tmp_path / 'photos'), cfg)                # 3 photos each are too few
    names = {'knife': 'toothbrush', 'coin': 'coin'}
    pens = [(crop, rgb, box, names[n], '') for crop, rgb, box, n, _ in photo_crops(tmp_path / 'photos')]
    assert script.build(clf, pens, cfg, min_photos=2)[0].unsafe == {'pen': True, 'coin': True}   # the app calls them pens
    m.save(cfg['object_memory']['file'])
    helped = with_memory(clf, cfg)
    frame = np.full((200, 300, 3), looks['coin'], np.uint8)
    assert helped(frame, (10, 10, 100, 70))['obj_class'] == 'coin'
    logits, _ = clf.logits_and_features(frame, (10, 10, 100, 70))
    assert np.allclose(logits, clf._logits(frame, (10, 10, 100, 70)), atol=1e-4)
