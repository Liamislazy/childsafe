"""Score the two-camera trials of 22-27/12 from numbers-only CSV files.

Nothing here chooses a threshold: every pass level comes from a file the team fills in BEFORE
measuring (template_limits()). A blank level is reported as not decided, never as a pass.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from childsafe.alerts.temporal import frames_to_events

VARIANTS = ('both', 'anchor')
FAULTS = {'che_dau_vat': 'Che đầu vật', 'mat_camera_b': 'Mất camera B', 'ghep_tre': 'Ghép trễ', 'moc_cu': 'Thiếu hoặc cũ mốc 3D'}
POSITIVE = ('unsafe_mouthing',)


def plan_trials(positions, orientations, repeats, seed) -> pd.DataFrame:
    """Shuffled near/far trials. Every position x orientation x repeat is one pair (a near and a far trial)."""
    rows, pair = [], 0
    for rep in range(1, repeats + 1):
        for p in positions:
            for o in orientations:
                pair += 1
                rows += [dict(pair=pair, position=p, orientation=o, repeat=rep, side=side) for side in ('gan', 'xa')]
    order = np.random.default_rng(seed).permutation(len(rows))
    plan = pd.DataFrame([rows[i] for i in order])
    plan.insert(0, 'trial', range(1, len(plan) + 1))
    plan['distance_mm'], plan['note'] = '', ''
    return plan


def predict_trials(log: pd.DataFrame, share=.5) -> pd.DataFrame:
    """One decision per trial from its frames (last attempt only), made without the labels.

    A variant says 'far' when more than `share` of the frames say far, 'possible' likewise,
    otherwise 'unknown'. `a_near` = camera 1 alone called it near in more than `share` of them.
    """
    log = log[pd.to_numeric(log['trial'], errors='coerce').notna()].copy()
    out = []
    for trial, g in log.groupby(log['trial'].astype(int)):
        last = g[g['attempt'] == g['attempt'].max()]
        row = dict(trial=trial, attempts=int(g['attempt'].nunique()), frames=len(last), a_near=bool(last['near1'].mean() > share))
        for v in VARIANTS:
            counts = last[f'verdict_{v}'].value_counts(normalize=True)
            row[v] = next((k for k in ('far', 'possible') if counts.get(k, 0) > share), 'unknown')
            reasons = last[f'reason_{v}'].dropna()
            reasons = reasons[reasons != '']
            row[f'reason_{v}'] = reasons.mode().iloc[0] if row[v] == 'unknown' and len(reasons) else ''
            row[f'far_frames_{v}'] = int((last[f'verdict_{v}'] == 'far').sum())
        out.append(row)
    return pd.DataFrame(out)


def score_pairs(labels: pd.DataFrame, predictions: pd.DataFrame):
    """(rows per pair, summary). Every planned pair stays in the denominator, measured or not."""
    if labels['trial'].duplicated().any() or predictions['trial'].duplicated().any():
        raise ValueError('a trial number appears twice')
    if set(labels['side']) - {'gan', 'xa'}:
        raise ValueError("side must be 'gan' or 'xa'")
    unknown = set(predictions['trial']) - set(labels['trial'])
    if unknown:
        raise ValueError(f'trials without a label: {sorted(unknown)}')
    m = labels.merge(predictions, on='trial', how='left')
    rows = []
    for pair, g in m.groupby('pair'):
        near, far = g[g['side'] == 'gan'], g[g['side'] == 'xa']
        if len(near) != 1 or len(far) != 1:
            raise ValueError(f'pair {pair} needs exactly one gan and one xa trial')
        near, far = near.iloc[0], far.iloc[0]
        row = dict(pair=pair, trial_gan=near.trial, trial_xa=far.trial,
                   a_near_gan=near.a_near, a_near_xa=far.a_near)
        for v in VARIANTS:
            done = isinstance(near[v], str) and isinstance(far[v], str)
            row.update({f'{v}_gan': near[v], f'{v}_xa': far[v],
                        f'{v}_correct': bool(done and near[v] != 'far' and far[v] == 'far'),
                        f'{v}_discriminated': bool(done and near[v] == 'possible' and far[v] == 'far'),
                        f'{v}_unknown_near': bool(done and near[v] == 'unknown' and far[v] == 'far')})
        rows.append(row)
    table = pd.DataFrame(rows)
    a_both = (table['a_near_gan'] == True) & (table['a_near_xa'] == True)      # noqa: E712 (missing is not True)
    summary = dict(pairs=len(table), pairs_a_near_twice=int(a_both.sum()),
                   trials_missing=int(m['a_near'].isna().sum()), trials_redone=int((m['attempts'] > 1).sum()),
                   distance_missing=int(pd.to_numeric(labels['distance_mm'], errors='coerce').isna().sum()))
    for v in VARIANTS:
        summary[v] = dict(pairs_correct=int(table[f'{v}_correct'].sum()),
                          pairs_discriminated=int(table[f'{v}_discriminated'].sum()),
                          pairs_unknown_near=int(table[f'{v}_unknown_near'].sum()),
                          pairs_correct_a_near_twice=int((table[f'{v}_correct'] & a_both).sum()),
                          pairs_discriminated_a_near_twice=int((table[f'{v}_discriminated'] & a_both).sum()),
                          near_vetoed=int((table[f'{v}_gan'] == 'far').sum()),
                          far_missed=int((table[f'{v}_xa'] == 'possible').sum()),
                          unknown=int((table[[f'{v}_gan', f'{v}_xa']] == 'unknown').sum().sum()))
    return table, summary


def score_faults(plan: pd.DataFrame, predictions: pd.DataFrame) -> pd.DataFrame:
    """A fault passes when NO frame of any of its trials argued against the original alert."""
    rows = []
    for fault in FAULTS:
        trials = plan.loc[plan['fault'] == fault, 'trial']
        p = predictions[predictions['trial'].isin(trials)]
        row = dict(fault=fault, name=FAULTS[fault], trials=len(trials), measured=len(p))
        for v in VARIANTS:
            row[f'far_frames_{v}'] = int(p[f'far_frames_{v}'].sum())
            row[f'pass_{v}'] = bool(len(trials) and len(p) == len(trials) and row[f'far_frames_{v}'] == 0)
        row['reason'] = '; '.join(sorted(set(p['reason_anchor']) - {''}))
        rows.append(row)
    return pd.DataFrame(rows)


def _is_held_sharp_reason(reason: str) -> bool:
    return 'held in hand' in str(reason or '')


def _is_near_mouth_reason(reason: str) -> bool:
    text = str(reason or '')
    return any(k in text for k in ('near mouth', 'object at mouth', 'at the mouth')) and not _is_held_sharp_reason(text)


def score_events(log: pd.DataFrame, labels: pd.DataFrame, min_level=2, tol_s=.5, merge_s=2.):
    """Compare the original alerts with both variants on the same frames.

    The log is one uninterrupted run (time restarts in every run: score runs separately). An
    original alert is true when it overlaps a danger label, false when it only overlaps a
    non-danger label, and unlabelled otherwise: unlabelled ones are counted but never called false.
    """
    log = log.sort_values('t')
    t, level = log['t'].to_numpy(float), log['level1'].to_numpy(float)
    base = level >= min_level
    reasons = log['reason1'].fillna('').astype(str).to_numpy()
    near_mouth_mask = np.array([_is_near_mouth_reason(r) for r in reasons], dtype=bool)
    held_sharp_mask = np.array([_is_held_sharp_reason(r) for r in reasons], dtype=bool)
    danger = labels['label'].isin(POSITIVE)
    hits = lambda s, e, rows: any(s <= r.end + tol_s and r.start - tol_s <= e for r in rows.itertuples())
    # Time that counts as negative: labelled non-danger, minus anything also labelled danger.
    cuts = sorted({*labels['start'].astype(float), *labels['end'].astype(float)})
    inside = lambda m, rows: any(r.start <= m <= r.end for r in rows.itertuples())
    negative_s = sum(b - a for a, b in zip(cuts, cuts[1:])
                     if inside((a + b) / 2, labels[~danger]) and not inside((a + b) / 2, labels[danger]))
    vetoed = {v: log[f'veto_{v}'].astype(str).isin(['1', 'True', '1.0']).to_numpy() for v in VARIANTS}
    rows = []
    for k, (s, e) in enumerate(frames_to_events(t, base, merge_s), 1):
        kind = 'dung' if hits(s, e, labels[danger]) else 'nham' if hits(s, e, labels[~danger]) else 'khong_nhan'
        inside_ep = (t >= s) & (t <= e)
        start = np.flatnonzero(inside_ep & base)[0]
        before = log[(t >= s - merge_s) & (t <= t[start])]
        ep_reason = reasons[start]
        row = dict(event=k, start_s=round(s, 3), end_s=round(e, 3), kind=kind,
                   held_sharp=bool((inside_ep & base & held_sharp_mask).any()),
                   near_mouth=bool((inside_ep & base & near_mouth_mask).any()),
                   b_lost=bool((before['mode'] == 'anchor').iloc[-1]),
                   opportunity=bool(((before['mode'] == 'anchor') & before['verdict_anchor'].isin(['far', 'possible'])).any()),
                   reason=ep_reason, refused=before['reason_anchor'].iloc[-1])
        for v in VARIANTS:
            left = np.flatnonzero(inside_ep & base & ~vetoed[v])
            row[f'{v}_kept'] = bool(len(left))
            row[f'{v}_added_ms'] = round((t[left[0]] - t[start]) * 1000, 1) if len(left) else math.nan
            keep = np.zeros(len(t), bool); keep[left] = True
            row[f'{v}_extra'] = max(0, len(frames_to_events(t, keep, merge_s)) - 1)
        rows.append(row)
    cols = ['event', 'start_s', 'end_s', 'kind', 'held_sharp', 'near_mouth', 'b_lost', 'opportunity', 'reason', 'refused'] + [
        f'{v}_{c}' for v in VARIANTS for c in ('kept', 'added_ms', 'extra')]
    table = pd.DataFrame(rows, columns=cols)
    positives = labels[danger]
    summary = dict(min_level=min_level, danger_events=int(danger.sum()), negative_labelled_min=round(negative_s / 60, 2),
                   alerts_true=int((table.kind == 'dung').sum()), alerts_false=int((table.kind == 'nham').sum()),
                   alerts_unlabelled=int((table.kind == 'khong_nhan').sum()),
                   alerts_held_sharp=int(table.held_sharp.sum()),
                   near_mouth_alerts_true=int(((table.kind == 'dung') & table.near_mouth).sum()),
                   near_mouth_alerts_false=int(((table.kind == 'nham') & table.near_mouth).sum()),
                   opportunities=int((table.opportunity & (table.kind == 'nham')).sum()))
    detected = lambda keep: [bool((keep & (t >= r.start - tol_s) & (t <= r.end + tol_s)).any()) for r in positives.itertuples()]
    original = detected(base)
    original_near_mouth = detected(base & near_mouth_mask)
    summary['danger_detected'] = sum(original)
    summary['near_mouth_danger_detected'] = sum(original_near_mouth)
    false, true = table[table.kind == 'nham'], table[table.kind == 'dung']
    for v in VARIANTS:
        after = detected(base & ~vetoed[v])
        after_near_mouth = detected(base & near_mouth_mask & ~vetoed[v])
        added = true.loc[true[f'{v}_kept'].astype(bool), f'{v}_added_ms']
        summary[v] = dict(false_fixed=int((~false[f'{v}_kept'].astype(bool)).sum()), false_new=int(false[f'{v}_extra'].sum()),
                          danger_lost=sum(a and not b for a, b in zip(original, after)),
                          near_mouth_danger_lost=sum(a and not b for a, b in zip(original_near_mouth, after_near_mouth)),
                          added_ms_p90=round(float(np.percentile(added, 90)), 1) if len(added) else math.nan,
                          added_n=len(added))
    extra_fixed = int((false['both_kept'].astype(bool) & ~false['anchor_kept'].astype(bool)).sum())
    extra_new = summary['anchor']['false_new'] - summary['both']['false_new']
    summary['anchor_delta'] = dict(
        extra_false_fixed=extra_fixed,
        extra_false_new=extra_new,
        net_extra_false_fixed=extra_fixed - extra_new,
        extra_danger_lost=summary['anchor']['danger_lost'] - summary['both']['danger_lost'],
        extra_near_mouth_danger_lost=summary['anchor']['near_mouth_danger_lost'] - summary['both']['near_mouth_danger_lost'],
    )
    return table, summary


def template_limits() -> dict:
    return dict(chot_ngay=None, xac_nhan=[],
                tai=dict(p90_gap_ms_max=None, stale_pct_max=None),
                dong_bo=dict(p90_abs_gap_ms_max=None, pair_pct_min=None),
                hieu_chuan=dict(px_max=None, mm_max=None),
                gan_xa=dict(pairs_correct_min=None, near_vetoed_max=None),
                loi=dict(pass_min=None),
                b_mat_mieng=dict(opportunities_min=None, net_false_fixed_min=None, danger_lost_max=None),
                do_tre=dict(added_ms_p90_max=None))


def judge(limits: dict, measured: dict) -> str:
    """'Đạt' / 'Không đạt' / 'Chưa đo' / 'Chưa chốt mức' for one criterion ({name}_max or {name}_min)."""
    if any(v is None for v in limits.values()):
        return 'Chưa chốt mức'
    if not measured:
        return 'Chưa đo'
    for key, limit in limits.items():
        name, side = key.rsplit('_', 1)
        value = measured.get(name)
        if value is None or not math.isfinite(float(value)):
            return 'Chưa đo'
        if (value > limit) if side == 'max' else (value < limit):
            return 'Không đạt'
    return 'Đạt'


def worst(frame: pd.DataFrame, column: str, largest=True):
    """Worst repeat; nan when any repeat has no number, so a failed repeat cannot be hidden."""
    v = pd.to_numeric(frame[column], errors='coerce')
    return math.nan if not len(v) or v.isna().any() else float(v.max() if largest else v.min())
