"""Ablation of the fused classifier from saved logits (no images or GPU needed).

The combination is chosen on validation only and printed before any test number. Intervals resample source
photos, not images, because the copies of one photo are not independent.

    .venv/Scripts/python scripts/evaluate_fusion.py --out outputs/fusion_report.json
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from childsafe.classifier.calibration import fit_temperature, softmax
from childsafe.classifier.fusion import high_probability_threshold, mean_risk_threshold, pool, pool_views

RUNS = ROOT / 'outputs/kaggle_v3/childsafe/outputs/runs'
MODELS = ['efficientnet_b0_group', 'efficientnet_b0_group_robust', 'mobilenetv3_large_100_group', 'vgg19_bn_group']


def interval(values, groups, rng, n=2000):
    """95% bootstrap interval of the mean of `values`, resampling whole groups."""
    _, inv = np.unique(groups, return_inverse=True)
    total, count = np.bincount(inv, values), np.bincount(inv)
    pick = rng.integers(0, len(count), (n, len(count)))
    return [round(float(x), 4) for x in np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--runs', type=Path, default=RUNS)
    ap.add_argument('--models', nargs='*', default=MODELS)
    ap.add_argument('--alpha', type=float, default=.05, help='allowed miss rate of unsafe objects')
    ap.add_argument('--out', type=Path)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    table = pd.read_csv(ROOT / 'data/splits/splits.csv')
    part = {s: table[table.split_group == s] for s in ('val', 'test')}
    saved = {m: np.load(a.runs / m / 'logits.npz', allow_pickle=True) for m in a.models}
    classes = [str(c) for c in saved[a.models[0]]['classes']]
    y = {s: part[s].category.map(classes.index).to_numpy() for s in part}
    g = {s: part[s].group.to_numpy() for s in part}
    unsafe = np.array([(table[table.category == c].label == 'unsafe').all() for c in classes])
    probs = {}
    for m, z in saved.items():
        assert [str(c) for c in z['classes']] == classes and all((z[f'{s}_targets'] == y[s]).all() for s in part), m
        t = fit_temperature(z['val_logits'], y['val'])
        for s in part:
            probs[m, s] = softmax(z[f'{s}_logits'], t)
    fused = lambda names, s: pool([probs[m, s] for m in names])
    options = [c for n in range(1, len(a.models) + 1) for c in itertools.combinations(a.models, n)]
    nll = lambda c: -np.log(fused(c, 'val')[np.arange(len(y['val'])), y['val']] + 1e-12).mean()
    acc = lambda c: (fused(c, 'val').argmax(1) == y['val']).mean()
    chosen = max(options, key=lambda c: (acc(c), -nll(c)))
    single = max(options[:len(a.models)], key=lambda c: (acc(c), -nll(c)))
    print('chosen on validation:', ' + '.join(chosen), '\nbest single on validation:', single[0], '\n')
    report = dict(chosen=chosen, single=single, alpha=a.alpha, rows=[])

    def row(name, names, views, s):
        p, t, gr = fused(names, s), y[s], g[s]
        if views:
            u, p = pool_views(p, gr)
            t = np.array([np.bincount(t[gr == k]).argmax() for k in u]); gr = u
        h = p.argmax(1); ok = h == t; danger = unsafe[t]
        f1 = np.mean([2 * ((h == c) & (t == c)).sum() / max((h == c).sum() + (t == c).sum(), 1) for c in np.unique(t)])
        r = dict(system=name, split=s, n=len(t), accuracy=round(float(ok.mean()), 4), ci=interval(ok, gr, rng),
                 macro_f1=round(float(f1), 4), unsafe_recall=round(float(unsafe[h][danger].mean()), 4))
        report['rows'].append(r)
        return r
    for s in ('test', 'val'):
        for name, names, views in (('one network', single, 0), ('+ fusion', chosen, 0), ('+ several views', chosen, 1)):
            print(row(name, names, views, s))
    print()
    pv, pt = (fused(chosen, s)[:, unsafe].sum(1) for s in ('val', 'test'))
    dv, dt = unsafe[y['val']], unsafe[y['test']]
    naive = np.sort(pv[dv]); k = int(a.alpha * (len(naive) + 1))
    rules = {'counting images': float(np.nextafter(naive[k - 1], 1)) if k else -1,
             'per object, on average': mean_risk_threshold(pv[dv], g['val'][dv], a.alpha),
             'per object, 90% sure': high_probability_threshold(pv[dv], g['val'][dv], a.alpha)}
    report['guarantee'] = []
    for name, t in rules.items():
        called_safe = pt <= t
        per = pd.Series(called_safe[dt]).groupby(g['test'][dt])
        r = dict(rule=name, threshold=round(float(t), 5), missed_views=round(float(per.mean().mean()), 4),
                 objects_with_any_miss=round(float(per.max().mean()), 4),
                 safe_objects_cleared=round(float(called_safe[~dt].mean()), 4))
        report['guarantee'].append(r); print(r)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
