"""Tune the early-warning filter on simulated movements and compare the searches at an equal budget.

    python scripts/tune_intent.py --method wolf --seeds 0 1 2
Tuning mixes speed laws, noise and frame rates; scripts/evaluate_intent.py tests on a law that is never used here.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from childsafe.evaluation import swarm
from childsafe.evaluation.reach_sim import common_threshold, judge, tuning_sets
from childsafe.vision.intent import DEFAULTS, scores

RANGES = dict(rest_noise=(.1, 3.), wander_noise=(1., 30.), reach_noise=(2., 60.), start_rate=(.1, 3.),
              mouth_prior=(.1, .6), abandon_rate=(.05, 3.), sensor_noise=(.02, .2), horizon=(.3, 1.35))
METHODS = dict(wolf=swarm.grey_wolf, swarm=swarm.particle_swarm, random=swarm.random_search)
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
RATE = .05


def settings(points):
    return {k: lo * (hi / lo) ** points[:, i] for i, (k, (lo, hi)) in enumerate(RANGES.items())}


def run(data, **s):
    return scores(data, device=DEVICE, dtype=torch.float32, **s)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--method', choices=METHODS, default='wolf')
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--out', default='outputs/intent')
    a = ap.parse_args()
    tune = tuning_sets()

    def score(points):
        per_set = [run(d, **settings(points)) for d in tune]
        return [np.mean([judge(s, d, common_threshold(one, tune, RATE))[0].mean() for s, d in zip(one, tune)])
                for one in zip(*per_set)]

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for seed in a.seeds:
        start = time.perf_counter()
        point, best, trace = METHODS[a.method](score, len(RANGES), seed=seed)
        found = {k: float(v[0]) for k, v in settings(point[None]).items()}
        result = dict(method=a.method, seed=seed, tuning_lead_s=best, settings=found, trace=trace.tolist(),
                      threshold=common_threshold([run(d, **found)[0] for d in tune], tune, RATE), seconds=round(time.perf_counter() - start, 1))
        (out / f'{a.method}_{seed}.json').write_text(json.dumps(result, indent=1))
        print(a.method, seed, f'tuning lead {best:.3f} s', {k: round(v, 3) for k, v in found.items()},
              result['seconds'], 's', flush=True)


if __name__ == '__main__':
    main()
