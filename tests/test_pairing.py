import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from childsafe.runtime.pairing import PairBuffer, estimate_offset
from childsafe.runtime.source import FramePacket

spec = importlib.util.spec_from_file_location('measure', Path(__file__).parents[1] / 'scripts/measure_two_cameras.py')
measure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(measure)


def packet(t, ok=True):
    return FramePacket(True if ok else None, t, 1, ok)


def test_pairs_are_closest_one_to_one_and_within_the_limit():
    buf = PairBuffer(max_gap_s=.02)
    for t in (0., .033, .066):
        buf.add(packet(t))
    b, gap = buf.match(packet(.035))
    assert b.received_t == .033 and gap == pytest.approx(-.002)
    assert buf.match(packet(.036))[0] is None        # .033 is used, .066 is too far away
    assert buf.match(packet(.07))[0].received_t == .066
    buf.add(packet(.1, ok=False))
    assert buf.match(packet(.1))[0] is None and math.isnan(buf.match(packet(.1, ok=False))[1])


def test_known_camera_delay_is_removed():
    buf = PairBuffer(max_gap_s=.01, offset_s=.05)
    buf.add(packet(1.05))
    assert buf.match(packet(1.))[1] == pytest.approx(0.)


def flashes(rng, seconds=20.):
    return np.cumsum(rng.uniform(.3, 1.4, int(seconds)))


@pytest.mark.parametrize('delay', [-.06, 0., .045])
def test_offset_is_recovered_from_an_irregular_light(delay):
    rng = np.random.default_rng(5)
    flips = flashes(rng)
    light = lambda t: 60. + 80. * (np.searchsorted(flips, t) % 2)
    shot = lambda phase: np.sort(np.arange(0, 15, 1 / 30) + phase + rng.normal(0, .002, 450))
    a, b = shot(0.), shot(.013)
    offset, corr = estimate_offset(a, light(a) + rng.normal(0, 3, 450), b + delay, .6 * light(b) + rng.normal(0, 3, 450))
    assert corr > .8 and offset == pytest.approx(delay, abs=.012)


def test_no_shared_light_gives_no_offset():
    rng = np.random.default_rng(1)
    t = np.arange(0, 10, 1 / 30)
    assert math.isnan(estimate_offset(t, rng.normal(100, 3, len(t)), t, rng.normal(100, 3, len(t)))[0])
    assert math.isnan(estimate_offset(t, np.full(len(t), 9.), t, np.full(len(t), 9.))[0])


def test_load_summary_counts_stale_and_lost_time():
    received = np.array([0., .2, .4, 2.4])
    s = measure.summarise(received, received + [.1, .3, .1, .1], 4., stale_s=.25)
    assert s['fps'] == 1. and s['stale_pct'] == 25. and s['lost_s'] == 2.
    assert measure.summarise([], [], 4., .25)['lost_s'] == 4.
    pairs = measure.pair_stats([0., .1, .2], [.02, .12, .22], [.01, .11, .9], 0., .05)
    late = measure.pair_stats([0.], [.005], [.01], 0., .05)      # B came after A was already taken
    assert late['pairs'] == 0
    assert pairs['pairs'] == 2 and pairs['p90_abs_gap_ms'] == pytest.approx(10.)
