"""Simulated hand movements around a face, to develop the early warning before real recordings exist.

Units: face widths from the mouth, y down. Speed laws: `minjerk` is the law inside the filter; `lognormal` rises
fast and brakes slowly; `twostep` stops short and then corrects. `twostep` is kept for the final test only: settings
tuned on one law looked twice as good on that law and half as good on another. None replaces recordings of people.
"""
import numpy as np

CONTACT = .35                                   # temporal.d_enter in configs/default.yaml
DECOYS = ('side', 'hair', 'chest', 'pass', 'abort', 'wave', 'wander')


def _progress(u, law, rng):
    u = np.clip(u, 0, 1)
    if law == 'minjerk':
        return u ** 3 * (10 - 15 * u + 6 * u * u)
    if law == 'twostep':
        first, share, late = rng.uniform(.6, .8), rng.uniform(.8, .95), rng.uniform(.5, .6)
        bump = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
        return share * bump(u / first) + (1 - share) * bump((u - late) / (1 - late))
    from scipy.special import erf
    sigma, mode = rng.uniform(.3, .55), rng.uniform(.3, .45)
    c = lambda x: .5 * (1 + erf((np.log(np.maximum(x, 1e-6)) - np.log(mode)) / (sigma * np.sqrt(2))))
    return c(u) / c(np.array(1.))


def _move(t, start, a, b, duration, law, rng):
    """Curved path from a to b, starting at time `start`."""
    s = _progress((t - start) / duration, law, rng)[:, None]
    side = np.array([-(b - a)[1], (b - a)[0]]) * rng.normal(0, .1)
    return a + (b - a) * s + side * np.sin(np.pi * s)


def one(kind, t, law, rng):
    """True path (T, 2) and movement onset."""
    angle, r = rng.uniform(.1, .9) * np.pi, rng.uniform(1.6, 3.8)
    home = np.array([np.cos(angle), np.sin(angle)]) * r
    onset, duration = rng.uniform(.6, 1.8), rng.uniform(.5, 1.5)
    if kind == 'mouth':
        return _move(t, onset, home, rng.normal(0, .06, 2), duration, law, rng), onset
    if kind == 'side':
        goal = np.array([rng.choice([-1, 1]) * rng.uniform(.65, 1.1), rng.uniform(-.7, .1)])
    elif kind == 'hair':
        goal = np.array([rng.uniform(-.5, .5), rng.uniform(-1.5, -.8)])
    elif kind == 'chest':
        goal = np.array([rng.uniform(-.8, .8), rng.uniform(1., 1.9)])
    elif kind == 'pass':
        goal = np.array([-home[0] * rng.uniform(.6, 1.2), rng.uniform(-.8, 1.6)])
    elif kind == 'abort':
        there = _move(t, onset, home, home * rng.uniform(.3, .55), duration * .7, law, rng)
        back = _move(t, onset + duration * .7 + rng.uniform(0, .4), np.zeros(2), home * .5, duration, law, rng)
        return there + back, onset
    elif kind == 'wave':
        path = home * .7 + np.array([1., .2]) * (rng.uniform(.3, .8) * np.sin(2 * np.pi * rng.uniform(.8, 2) * t))[:, None]
        return path, onset
    else:
        steps = rng.normal(0, 1, (len(t), 2))
        kernel = np.hanning(9); kernel /= kernel.sum()
        smooth = np.stack([np.convolve(steps[:, i], kernel, 'same') for i in (0, 1)], 1)
        return home + np.cumsum(smooth, 0) * rng.uniform(.05, .2), onset
    return _move(t, onset, home, goal, duration, law, rng), onset


def dataset(n, seed, law='minjerk', fps=12., seconds=4.2, noise=(.03, .08), dropout=.12):
    """Half reaches to the mouth, half decoys that never come within CONTACT. Times are shared by all tracks."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, seconds, 1 / fps)
    fine = np.linspace(0, seconds, 600)
    seen, contact, onset, kinds = [], [], [], []
    while len(seen) < n:
        kind = 'mouth' if len(seen) % 2 == 0 else DECOYS[(len(seen) // 2) % len(DECOYS)]
        state = rng.bit_generator.state
        path, start = one(kind, fine, law, rng) if kind != 'wander' else one(kind, t, law, rng)
        near = np.flatnonzero(np.linalg.norm(path, axis=1) < CONTACT)
        if (kind == 'mouth') != bool(len(near)):
            assert rng.bit_generator.state != state
            continue
        grid = fine if kind != 'wander' else t
        track = np.stack([np.interp(t, grid, path[:, i]) for i in (0, 1)], 1)
        track = track + rng.normal(0, rng.uniform(*noise), track.shape)
        track[rng.random(len(t)) < dropout] = np.nan
        seen.append(track); kinds.append(kind); onset.append(start)
        contact.append(grid[near[0]] if len(near) else np.inf)
    return dict(t=t, track=np.stack(seen), contact=np.array(contact), onset=np.array(onset), kind=np.array(kinds))


def tuning_sets(n=196, seed=11):
    """Different speed laws, noise and frame rates, so a search cannot win by learning one simulator by heart."""
    return [dataset(n, seed), dataset(n, seed + 1, 'lognormal', noise=(.04, .12)),
            dataset(n, seed + 2, 'lognormal', fps=7., dropout=.2)]


def held(score, hold=2):
    """Lowest score over the last `hold` frames: an alarm needs that many frames in a row."""
    score = np.asarray(score, float)
    out = score.copy()
    for k in range(1, hold):
        out[k:] = np.minimum(out[k:], score[:-k])
        out[:k] = -np.inf
    return out


def judge(score, data, threshold, hold=2):
    """score: (time, tracks). Returns seconds of warning per reach (0 when late or missed), whether each decoy
    caused an alarm, and whether each reach was alarmed before it began (luck: no warning is credited)."""
    over = held(score, hold) >= threshold
    when = np.where(over.any(0), data['t'][over.argmax(0)], np.inf)
    mouth = data['kind'] == 'mouth'
    early = when[mouth] < data['onset'][mouth]
    lead = np.where(early, 0, np.maximum(data['contact'][mouth] - when[mouth], 0))
    return lead, np.isfinite(when[~mouth]), early


def threshold_at(score, data, false_rate=.05, hold=2):
    """Lowest threshold whose alarms on decoys, and alarms before a reach begins, both stay within `false_rate`."""
    h, mouth = held(score, hold), data['kind'] == 'mouth'
    before = np.where(data['t'][:, None] < data['onset'][mouth], h[:, mouth], -np.inf)
    limits = []
    for peak in (h[:, ~mouth].max(0), before.max(0)):
        limits.append(np.sort(peak)[::-1][int(false_rate * len(peak))])
    return float(np.nextafter(max(limits), np.inf))


def common_threshold(scores, sets, false_rate=.05, hold=2):
    """One threshold for every condition: the strictest one, since the app cannot know which condition it is in."""
    return max(threshold_at(s, d, false_rate, hold) for s, d in zip(scores, sets))
