"""The detector of many names (vision/open_names.py), with a made-up network: only the arithmetic around it is tested."""
import numpy as np
import torch

from childsafe.config import load_config
from childsafe.vision.detection import Detection
from childsafe.vision.open_names import MissedObjects, OpenNameDetector

NAMES = ['bread', 'shirt', 'remote control', 'glasses']


class Network(torch.nn.Module):
    """Three boxes in the 640-pixel square: bread, a shirt, and bread again on the same place."""

    def forward(self, x):
        boxes = torch.tensor([[64., 64, 192, 192], [320, 0, 640, 300], [66, 66, 192, 192]]).T[None]
        scores = torch.full((1, len(NAMES), 3), -9.)
        scores[0, 0, 0], scores[0, 1, 1], scores[0, 0, 2] = 2., 3., 1.
        parts = torch.full((1, 1, 160, 160), -1.)
        parts[0, 0, 16:48, 16:32] = 1.                          # the left half of the bread
        return boxes, scores, torch.ones(1, 1, 3), parts


def detector():
    d = OpenNameDetector.__new__(OpenNameDetector)
    d.error, d.names, d.checksum, d.size, d.device, d._run, d._half = '', NAMES, '', 640, torch.device('cpu'), Network(), False
    return d


def test_boxes_and_masks_come_back_in_picture_pixels():
    look = detector().look(np.zeros((160, 320, 3), np.uint8))      # half the network's size
    found = look.objects(.3)
    assert [NAMES[o.name] for o in found] == ['shirt', 'bread']    # one bread, not two
    bread = found[1]
    assert np.allclose(bread.box, (32, 32, 96, 96), atol=.01) and bread.mask.shape == (160, 320)
    ys, xs = np.nonzero(bread.mask)
    assert abs(xs.min() - 32) <= 1 and abs(xs.max() - 63) <= 1 and abs(ys.max() - 95) <= 1


def test_scores_for_a_box_somebody_else_found():
    look = detector().look(np.zeros((160, 320, 3), np.uint8))
    scores, there = look.names_of([(33, 33, 96, 96), (200, 120, 220, 150)])
    assert there.tolist() == [True, False] and NAMES[scores[0].argmax()] == 'bread'
    assert look.names_of([])[0].shape == (0, len(NAMES))


def test_only_missed_objects_that_somebody_can_hold_are_added():
    missed = MissedObjects(detector(), load_config())
    picture = np.zeros((160, 320, 3), np.uint8)
    added = missed(picture, [])
    assert [(d.label, d.source) for d in added] == [('bread', 'open names')]          # not the shirt
    assert missed(picture, [Detection((32, 32, 96, 96), 'cake', .5)]) == []             # YOLO has it already
    assert len(missed(picture, [Detection((0, 0, 320, 160), 'person', .9)])) == 1


def test_yolos_spelling_for_the_rules():
    assert MissedObjects(detector(), load_config()).labels[2] == 'remote'


def test_a_missing_file_is_reported_not_raised(tmp_path):
    d = OpenNameDetector(tmp_path / 'none.pt', 'cpu')
    assert not d.ok and d.error and d.look(np.zeros((9, 9, 3), np.uint8)) is None
