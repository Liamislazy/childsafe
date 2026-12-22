import numpy as np
import pytest

from childsafe.classifier.fusion import (FusedClassifier, high_probability_threshold, mean_risk_threshold, pool,
                                         pool_views)


def test_pool_is_a_distribution_and_repeating_a_view_adds_no_confidence():
    p = np.array([[.7, .2, .1], [.6, .3, .1]])
    assert pool(p).sum() == pytest.approx(1)
    assert pool(np.stack([p[0]] * 9)) == pytest.approx(p[0])      # nine copies of one look are one look
    names, q = pool_views(np.vstack([p, p[:1]]), [5, 5, 2])
    assert names.tolist() == [2, 5] and q[0] == pytest.approx(p[0]) and q[1] == pytest.approx(pool(p))


def test_one_photo_with_many_copies_counts_once():
    scores = np.r_[np.full(500, .01), np.linspace(.5, .9, 39)]    # 500 copies of one hard photo + 39 photos
    groups = np.r_[np.zeros(500), np.arange(1, 40)]
    t = mean_risk_threshold(scores, groups, .05)                  # budget .05*41-1 = 1.05 photos
    assert .01 <= t < .5
    assert mean_risk_threshold(scores, groups, .02) == -1         # budget below zero: never call it safe


def test_tied_scores_do_not_slip_past_the_budget():
    t = mean_risk_threshold(np.full(40, .3), np.arange(40), .05)
    assert t < .3


@pytest.mark.parametrize('rule,delta', [(mean_risk_threshold, None), (high_probability_threshold, .1)])
def test_promises_hold_on_grouped_data(rule, delta):
    """Simulated objects: difficulty is shared by the copies of a photo; hard photos have more copies."""
    rng, alpha = np.random.default_rng(1), .1

    def draw(n):
        centre = rng.normal(2, 1.2, n)
        copies = np.where(centre < 1, 12, 2)
        g = np.repeat(np.arange(n), copies)
        return 1 / (1 + np.exp(-(centre[g] + rng.normal(0, .3, len(g))))), g
    big, bg = draw(20000)
    counts = np.bincount(bg)
    mean_miss = lambda t: (np.bincount(bg, big <= t) / counts).mean()
    any_miss = lambda t: (np.bincount(bg, big <= t) > 0).mean()
    grouped = []
    for _ in range(300):
        s, g = draw(60)
        grouped.append(rule(s, g, alpha) if delta is None else rule(s, g, alpha, delta))
    if delta is None:
        assert np.mean([mean_miss(t) for t in grouped]) <= alpha + .005
    else:
        assert np.mean([any_miss(t) > alpha for t in grouped]) <= delta + .04
    assert max(grouped) > 0                                       # not satisfied by refusing everything


def test_too_few_objects_gives_no_promise():
    assert high_probability_threshold(np.full(20, .9), np.arange(20), .05) == -1


def test_fused_classifier_keeps_the_live_interface_and_rejects_mixed_classes():
    class Member:
        classes, unsafe, unknown = ['knife', 'toy'], np.array([True, False]), np.array([False, False])

        def __init__(self, p):
            self.p = np.array(p)

        def probabilities(self, rgb, box=None):
            return self.p
    out = FusedClassifier([], members=[Member([.9, .1]), Member([.6, .4])])(None)
    assert out['obj_class'] == 'knife' and .6 < out['p_unsafe_cal'] < .9
    assert set(out) == {'p_unsafe_raw', 'p_unsafe_cal', 'obj_class', 'obj_conf', 'p_unknown_cal', 'top3'}
    other = Member([.5, .5]); other.classes = ['toy', 'knife']
    with pytest.raises(ValueError):
        FusedClassifier([], members=[Member([.9, .1]), other])
