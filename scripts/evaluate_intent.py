"""Early warning on simulated movements: the tuned filter against the simple rules it has to beat.

    python scripts/evaluate_intent.py
Settings and thresholds come from the tuning movements only (scripts/tune_intent.py); every row here is fresh.
Simulation only: it shows whether the method can work, not how it does on people.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import torch

from childsafe.evaluation.reach_sim import CONTACT, common_threshold, dataset, judge, tuning_sets
from childsafe.vision.intent import scores

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
FOLDER = Path('outputs/intent')


def ewm(x, a):
    out, last = np.empty_like(x), np.full(x.shape[1], np.nan)
    for i, row in enumerate(x):
        last = np.where(np.isnan(row), last, np.where(np.isnan(last), row, a * row + (1 - a) * last))
        out[i] = last
    return out


def distance_rule(d, a=.5):
    return -np.nan_to_num(ewm(np.linalg.norm(d['track'], axis=2).T, a), nan=9.)


def time_rule(d, a=.5, b=.5, contact=CONTACT):
    """The rule in the app: remaining distance over approach speed."""
    x = -distance_rule(d, a)
    v = np.maximum(ewm(np.vstack([np.zeros(x.shape[1]), -np.diff(x, axis=0)]) / np.diff(d['t'])[0], b), 1e-3)
    return -np.minimum(np.maximum(x - contact, 0) / v, 50)


def filter_score(d, settings):
    return scores(d, device=DEVICE, dtype=torch.float32, **settings)[0]


def limit(method, tune, rate=.05):
    return common_threshold([method(d) for d in tune], tune, rate)


def best_rule(rule, grid, tune):
    def lead(g):
        t = limit(lambda d: rule(d, *g), tune)
        return np.mean([judge(rule(d, *g), d, t)[0].mean() for d in tune])
    return max(grid, key=lead)


def line(name, score, data, threshold):
    lead, false, early = judge(score, data, threshold)
    rng = np.random.default_rng(0)
    low, high = np.quantile(rng.choice(lead, (2000, len(lead))).mean(1), [.025, .975])
    row = dict(method=name, warned=float((lead > 0).mean()), warned_200ms=float((lead >= .2).mean()),
               mean_lead_s=float(lead.mean()), ci=[float(low), float(high)], false_alarm=float(false.mean()),
               before_onset=float(early.mean()))
    print(f"  {name:26s} warned {row['warned']:4.0%}  >=0.2s {row['warned_200ms']:4.0%}  lead {lead.mean():.3f} s "
          f"[{low:.3f}-{high:.3f}]  false {false.mean():5.1%}  before onset {early.mean():.1%}")
    return row


def main():
    tune = tuning_sets()
    runs = [json.loads(p.read_text()) for p in sorted(FOLDER.glob('*_[0-9].json'))]
    # the search with the best typical run wins, then its best run: one lucky run does not choose the method
    typical = {m: float(np.median([r['tuning_lead_s'] for r in runs if r['method'] == m])) for m in {r['method'] for r in runs}}
    winner = max(typical, key=typical.get)
    best = max((r for r in runs if r['method'] == winner), key=lambda r: r['tuning_lead_s'])
    print('typical tuning lead', {k: round(v, 3) for k, v in typical.items()}, '->', winner)
    fresh = dataset(1400, 31, 'twostep')
    for r in runs:
        lead, false, _ = judge(filter_score(fresh, r['settings']), fresh, r['threshold'])
        r['fresh_lead_s'], r['fresh_false_alarm'] = float(lead.mean()), float(false.mean())
        print(f"  {r['method']:7s} run {r['seed']}  tuning {r['tuning_lead_s']:.3f} s  fresh {lead.mean():.3f} s  false {false.mean():.1%}")
    alphas = (.3, .5, .7, 1.)
    d_best = best_rule(distance_rule, [(a,) for a in alphas], tune)
    t_best = best_rule(time_rule, list(itertools.product(alphas, (.2, .4, .7, 1.), (0., CONTACT))), tune)
    methods = {'distance (tuned)': lambda d: distance_rule(d, *d_best), 'time left (tuned)': lambda d: time_rule(d, *t_best),
               'filter, first guess': lambda d: filter_score(d, {}),
               f"filter + {best['method']}": lambda d: filter_score(d, best['settings'])}
    limits = {n: limit(m, tune) for n, m in methods.items()}
    tests = {'new speed law': dict(seed=31), 'new law, twice the noise': dict(seed=32, noise=(.06, .16)),
             'new law, 6 frames/s': dict(seed=33, fps=6.), 'new law, 30% frames lost': dict(seed=34, dropout=.3)}
    report = dict(runs=[{k: v for k, v in r.items() if k != 'trace'} for r in runs], chosen=best, distance=d_best, time_left=t_best, thresholds=limits, tests={})
    for name, kw in tests.items():
        data = dataset(1400, law='twostep', **kw)
        print(name)
        report['tests'][name] = [line(n, m(data), data, limits[n]) for n, m in methods.items()]
    print('trade-off on the new law: false alarms allowed while tuning -> warning time')
    data = dataset(1400, 31, 'twostep')
    for rate in (.05, .1, .2, .3):
        for n, m in list(methods.items())[1:]:
            lead, false, _ = judge(m(data), data, limit(m, tune, rate))
            report.setdefault('trade_off', []).append(dict(allowed=rate, method=n, mean_lead_s=float(lead.mean()),
                                                           warned_200ms=float((lead >= .2).mean()), false_alarm=float(false.mean())))
            print(f"  {rate:.0%} {n:26s} lead {lead.mean():.3f} s  >=0.2s {(lead >= .2).mean():4.0%}  false {false.mean():.1%}")
    (FOLDER / 'report.json').write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
