import numpy as np
import pytest
import torch

from childsafe.evaluation.reach_sim import CONTACT, dataset, held, judge, threshold_at
from childsafe.evaluation.swarm import grey_wolf, particle_swarm, random_search
from childsafe.vision.intent import GOALS, TIME_LEFT, IntentFilter, scores


def reach(goal, fps=12., home=(.6, 2.6), wait=1., duration=1.):
    t = np.arange(0, wait + duration + .3, 1 / fps)
    u = np.clip((t - wait) / duration, 0, 1)
    s = u ** 3 * (10 - 15 * u + 6 * u * u)
    return t, np.array(home) + (np.array(goal) - home) * s[:, None]


def run(t, path):
    f, out = IntentFilter(), []
    for p, dt in zip(path, np.diff(t, prepend=t[0])):
        out.append((float(f.step(p, dt).arriving()[0, 0]), f.goals()[0, 0].numpy().copy()))
    return np.array([a for a, _ in out]), np.stack([g for _, g in out])


def test_weights_stay_a_distribution_and_missing_frames_are_survived():
    t, path = reach((0, 0))
    path[8:12] = np.nan
    f = IntentFilter()
    for p, dt in zip(path, np.diff(t, prepend=t[0])):
        f.step(p, dt)
        assert float(f.weight.sum()) == pytest.approx(1) and torch.isfinite(f.mean).all()
        assert float(torch.linalg.eigvalsh(f.cov).min()) > -1e-6


def test_a_reach_to_the_mouth_is_called_before_contact_and_an_ear_scratch_is_not():
    t, path = reach((0, 0))
    p, goals = run(t, path)
    before = np.linalg.norm(path, axis=1) > CONTACT
    assert p[t < 1.].max() < .1                                    # resting hand: silent
    assert p[before].max() > .3 and goals[before][-1].argmax() == 0
    ear, ear_goals = run(*reach(GOALS[2]))
    assert ear.max() < p[before].max() and ear_goals[ear_goals.sum(1).argmax()].argmax() == 2


def test_nothing_seen_means_nothing_claimed():
    f = IntentFilter()
    for _ in range(5):
        f.step([np.nan, np.nan], .1)
    assert float(f.arriving()[0, 0]) == 0.


def test_many_settings_at_once_match_one_at_a_time():
    d = dataset(6, 3)
    both = scores(d, reach_noise=[5., 20.], horizon=[.6, 1.2])
    for i, (n, h) in enumerate(((5., .6), (20., 1.2))):
        assert np.allclose(both[i], scores(d, reach_noise=n, horizon=h)[0])


def test_simulated_reaches_touch_the_mouth_zone_and_decoys_never_do():
    d = dataset(56, 5, 'lognormal')
    mouth = d['kind'] == 'mouth'
    assert np.isfinite(d['contact'][mouth]).all() and np.isinf(d['contact'][~mouth]).all()
    assert (d['contact'][mouth] > d['onset'][mouth]).all()


def test_alarm_needs_two_frames_and_luck_earns_no_warning():
    d = dict(t=np.arange(6.), contact=np.array([5., 5., np.inf]), onset=np.array([1., 3., 1.]),
             kind=np.array(['mouth', 'mouth', 'side']))
    s = np.array([[0, 1, 0], [0, 1, 1], [1, 1, 0], [1, 1, 1], [1, 1, 0], [1, 1, 1.]])
    lead, false, early = judge(s, d, .5)
    assert lead.tolist() == [2., 0.] and early.tolist() == [False, True] and not false.any()
    assert np.isneginf(held(s)[0]).all()


def test_threshold_keeps_the_false_alarm_budget_on_its_own_data():
    d = dataset(280, 7)
    s = -np.nan_to_num(np.linalg.norm(d['track'], axis=2).T, nan=9.)
    for rate in (0., .05, .2):
        _, false, early = judge(s, d, threshold_at(s, d, rate))
        assert false.mean() <= rate and early.mean() <= rate


@pytest.mark.parametrize('search', [grey_wolf, particle_swarm, random_search])
def test_searches_spend_the_same_budget_stay_inside_and_find_the_hill(search):
    seen = []

    def score(x):
        seen.append(x)
        return -((x - .7) ** 2).sum(1)
    point, best, trace = search(score, 3, n=6, rounds=20, seed=1)
    seen = np.vstack(seen)
    assert len(seen) == 120 and seen.min() >= 0 and seen.max() <= 1
    assert best == pytest.approx(-((point - .7) ** 2).sum()) and best > -.03 and (np.diff(trace) >= 0).all()
