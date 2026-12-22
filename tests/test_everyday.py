"""Training and scoring on everyday photos (scripts/*_everyday*.py, data/everyday.py)."""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from childsafe.data.everyday import moved_box, placed_view, webcam_batch


def test_a_moved_box_stays_in_the_picture_and_keeps_most_of_the_object():
    rng = np.random.default_rng(0)
    for _ in range(300):
        x0, y0, x1, y1 = moved_box((30, 40, 90, 60), 120, 100, rng)
        assert 0 <= x0 < x1 <= 120 and 0 <= y0 < y1 <= 100
        seen = max(0, min(x1, 90) - max(x0, 30)) * max(0, min(y1, 60) - max(y0, 40)) / (60 * 20)
        assert seen > .4


def test_training_damage_keeps_shape_and_range():
    crop = np.random.default_rng(0).integers(0, 256, (80, 140, 3), np.uint8)
    for context in (False, True):
        view = placed_view(crop, (20, 20, 120, 60), 64, np.random.default_rng(1), context)
        assert view.shape == (64, 64, 3) and view.dtype == np.uint8
    batch = torch.rand(6, 3, 64, 64)
    out = webcam_batch(batch.clone())
    assert out.shape == batch.shape and out.min() >= 0 and out.max() <= 1 and not torch.equal(out, batch)


def test_pictures_that_may_show_children_are_left_out():
    from build_everyday_set import CHILD
    for caption in ('A little girl holding a fork', 'Two kids eat cake', 'A toddler at a table', 'a young boy with a knife'):
        assert CHILD.search(caption)
    for caption in ('A man cuts bread', 'A knife on a cutting board', 'A kidney bean salad'):
        assert not CHILD.search(caption)


def test_group_rule_calls_knife_or_fork_dangerous_and_doubt_unknown():
    from evaluate_everyday import called
    classes = ['fork', 'knife', 'spoon', 'other']
    unsafe, unknown = np.array([1, 1, 0, 0], bool), np.array([0, 0, 0, 1], bool)
    p = np.array([[.45, .45, .05, .05], [.05, .05, .85, .05], [.3, .3, .4, 0.], [.1, .1, 0., .8]])
    danger, safe = called(p, unsafe, unknown, group=True)
    assert danger.tolist() == [True, False, False, False] and safe.tolist() == [False, True, False, False]
    assert not called(p, unsafe, unknown, group=False)[0].any()          # the rule before 23/12/2026
