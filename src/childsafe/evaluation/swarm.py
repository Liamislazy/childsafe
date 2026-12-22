"""Derivative-free search in the unit cube, for settings whose score cannot be differentiated (alarms, thresholds).

`grey_wolf` is the Grey Wolf Optimizer (Mirjalili et al., 2014). It is known to favour optima at the origin (Niu et
al., 2019) and to be close to particle swarm (Camacho-Villalon et al., 2022), so it is always run next to
`particle_swarm` and `random_search` with the same number of evaluations.

score(points) takes (n, dims) and returns n values; larger is better.
"""
import numpy as np


def random_search(score, dims, n=8, rounds=25, seed=0):
    rng = np.random.default_rng(seed)
    points = rng.random((n * rounds, dims))
    values = np.concatenate([score(points[i:i + n]) for i in range(0, len(points), n)])
    return points[values.argmax()], float(values.max()), np.maximum.accumulate(values.reshape(rounds, n).max(1))


def grey_wolf(score, dims, n=8, rounds=25, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, dims))
    leaders, best = np.empty((0, dims)), np.empty(0)
    trace = []
    for r in range(rounds):
        values = np.asarray(score(x))
        pool, pooled = np.vstack([leaders, x]), np.r_[best, values]
        top = np.argsort(-pooled, kind='stable')[:3]                  # alpha, beta, delta: the best seen so far
        leaders, best = pool[top], pooled[top]
        trace.append(best[0])
        a = 2 * (1 - r / max(rounds - 1, 1))                          # from exploring to closing in
        pull = 2 * a * rng.random((3, n, dims)) - a
        c = 2 * rng.random((3, n, dims))
        lead = leaders[:, None]
        gap = np.abs(c * lead - x)
        x = np.clip((lead - pull * gap).mean(0), 0, 1)
    return leaders[0], float(best[0]), np.array(trace)


def particle_swarm(score, dims, n=8, rounds=25, seed=0):
    rng = np.random.default_rng(seed)
    x, v = rng.random((n, dims)), np.zeros((n, dims))
    own, own_value, trace = x.copy(), np.full(n, -np.inf), []
    for _ in range(rounds):
        values = np.asarray(score(x))
        better = values > own_value
        own[better], own_value[better] = x[better], values[better]
        lead = own[own_value.argmax()]
        trace.append(own_value.max())
        v = .7298 * v + 1.4962 * (rng.random((n, dims)) * (own - x) + rng.random((n, dims)) * (lead - x))
        x = np.clip(x + v, 0, 1)
    return own[own_value.argmax()], float(own_value.max()), np.array(trace)
