"""Compare alert systems on labelled, consented adult/doll trial videos (docs/visef/thi_nghiem.md).

Every system sees the same videos and labels, so differences are paired: the same event is either
caught by both, by one, or by neither (exact McNemar test). Scores reuse the strict session metrics.
"""
from __future__ import annotations

import copy

import pandas as pd
from scipy.stats import binomtest

from childsafe.alerts.processor import Components
from childsafe.evaluation.events import distance_only_levels
from childsafe.evaluation.product_report import evaluate_session, pool_reports
from childsafe.evaluation.replay import aggregate_results, replay

VIDEO_COLUMNS = {'video', 'split', 'subject', 'condition', 'consent'}
LABEL_COLUMNS = {'video', 'start', 'end', 'label', 'activity'}
LABELS = {'unsafe_mouthing', 'non_event', 'uncertain'}
BASELINE, FULL = 'distance_only', 'full'


def validate(videos: pd.DataFrame, labels: pd.DataFrame) -> None:
    """Stop before any processing when the trial tables would make the result invalid."""
    for frame, need, name in ((videos, VIDEO_COLUMNS, 'videos.csv'), (labels, LABEL_COLUMNS, 'labels.csv')):
        if need - set(frame.columns):
            raise ValueError(f'{name} is missing columns: {sorted(need - set(frame.columns))}')
    if videos.video.duplicated().any():
        raise ValueError('each video must appear once in videos.csv')
    if not videos.split.isin(['dev', 'test']).all():
        raise ValueError("split must be 'dev' or 'test'")
    no_consent = videos.video[videos.consent.astype(str).str.strip().str.lower() != 'yes'].tolist()
    if no_consent:
        raise ValueError(f'written adult consent (or doll-only, marked yes) is required: {no_consent}')
    shared = videos.groupby('subject').split.nunique()
    if (shared > 1).any():
        raise ValueError(f'a subject may not be in both dev and test: {shared[shared > 1].index.tolist()}')
    if not set(labels.label) <= LABELS:
        raise ValueError(f'labels must be among {sorted(LABELS)}')
    if set(labels.video) - set(videos.video):
        raise ValueError(f'labels for unknown videos: {sorted(set(labels.video) - set(videos.video))}')


def systems(cfg: dict) -> dict:
    """name -> (config, components, is distance-only baseline). Alert-layer changes only: same features."""
    hazard_only = copy.deepcopy(cfg)
    hazard_only['rules']['any_object_danger'] = False
    no_dwell = copy.deepcopy(cfg)
    no_dwell['rules']['dwell_danger_s'] = 0.
    return {BASELINE: (cfg, None, True),
            FULL: (cfg, None, False),
            'known_hazards_only': (hazard_only, None, False),
            'no_dwell': (no_dwell, None, False),
            'no_smoothing': (cfg, Components.from_off(['smoothing']), False),
            'no_temporal_vote': (cfg, Components.from_off(['n_of_m']), False)}


def _levels(features, cfg, components, baseline):
    out = replay(features, cfg, components)
    if baseline:
        field = 'd_' + cfg['landmarks']['normalizer']
        out['level'] = distance_only_levels(features[field].to_numpy(), cfg['temporal']['d_enter'])
    return aggregate_results(out)


def score_system(records: list[dict], components=None, baseline=False, cfg=None) -> dict:
    """records: dicts with features, labels, duration. Returns pooled metrics plus per-interval hits."""
    reports, events, negatives = [], [], []
    for record in records:
        features, labels = record['features'], record['labels']
        reports.append(evaluate_session(features, labels, cfg, 0., record['duration'],
                                        components=components, baseline=baseline))
        frames = _levels(features, cfg, components, baseline)
        for row in labels.itertuples():
            alarmed = bool(((frames.t >= row.start) & (frames.t < row.end) & (frames.level >= 2)).any())
            if row.label == 'unsafe_mouthing':
                events.append((record['video'], row.start, row.activity, alarmed))
            elif row.label == 'non_event':
                negatives.append((row.activity, alarmed))
    pooled = pool_reports(reports)
    by = pd.DataFrame(negatives, columns=['activity', 'alarmed'])
    pooled['false_alarm_clips_by_activity'] = {
        name: f'{int(g.alarmed.sum())}/{len(g)}' for name, g in by.groupby('activity')}
    ev = pd.DataFrame(events, columns=['video', 'start', 'activity', 'alarmed'])
    pooled['hits_by_activity'] = {name: f'{int(g.alarmed.sum())}/{len(g)}' for name, g in ev.groupby('activity')}
    pooled['event_hits'] = [e[-1] for e in events]
    return pooled


def paired_p(a: list[bool], b: list[bool]) -> dict:
    """Exact McNemar test on the same events."""
    only_a = sum(x and not y for x, y in zip(a, b, strict=True))
    only_b = sum(y and not x for x, y in zip(a, b, strict=True))
    n = only_a + only_b
    return dict(only_first=only_a, only_second=only_b, p=float(binomtest(only_a, n).pvalue) if n else 1.)


def compare(records: list[dict], cfg: dict) -> dict:
    result = {name: score_system(records, components, baseline, c)
              for name, (c, components, baseline) in systems(cfg).items()}
    for name, r in result.items():
        if name != FULL:
            r['versus_full'] = paired_p(result[FULL]['event_hits'], r['event_hits'])
    return result


def markdown(result: dict, title: str) -> str:
    def num(v, pct=False):
        return '—' if v is None else f'{100 * v:.0f}%' if pct else f'{v:.1f}'

    def ci(v, pct=False):
        return '' if v is None else f' [{num(v[0], pct)}–{num(v[1], pct)}]'
    lines = [f'# {title}', '',
             '| Hệ thống | Sự kiện bắt được | Độ nhạy [KTC 95%] | Báo nhầm/giờ [KTC 95%] | Trễ trung vị (s) | p so với hệ đầy đủ |',
             '|---|---|---|---|---|---|']
    for name, r in result.items():
        p = r.get('versus_full')
        lines.append(f"| {name} | {r['hits']}/{r['events']} | {num(r['event_recall'], True)}{ci(r['recall_wilson_95'], True)} "
                     f"| {num(r['false_alarms_per_hour'])}{ci(r['fa_poisson_95'])} | {num(r['latency_median_s'])} "
                     f"| {'—' if p is None else format(p['p'], '.3f')} |")
    full = result[FULL]
    lines += ['', '## Hệ đầy đủ theo loại hành động', '', '| Hành động | Loại | Có báo nguy hiểm |', '|---|---|---|']
    lines += [f'| {k} | nguy hiểm (nên báo) | {v} |' for k, v in full['hits_by_activity'].items()]
    lines += [f'| {k} | bình thường (không nên báo) | {v} |' for k, v in full['false_alarm_clips_by_activity'].items()]
    lines += ['', f"Thời gian âm tính: {60 * full['negative_hours']:.1f} phút. Khoảng tin cậy giả định các sự kiện độc lập; "
              'nhiều lần diễn của cùng một người không hoàn toàn độc lập. p: McNemar chính xác trên cùng sự kiện.', '']
    return '\n'.join(lines)
