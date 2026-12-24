"""Pool multiple blind live_eval_session.py runs into an audited dev/test ViSEF summary report.

    python scripts/pool_live_eval.py --root outputs/live_eval --split dev
    python scripts/pool_live_eval.py --root outputs/live_eval --split test --out outputs/live_eval/test_report

Audits performed automatically before trusting pooled numbers:
  1. Strict subject disjointness between `dev` and `test` (flags any subject appearing in both).
  2. Written consent & blind labeling verification for every `adult` session.
  3. Provenance lock verification across sessions in the split (code/config/classifier/detector SHA256).
  4. Pooled event recall, negative hours, FA/hour + 95% Poisson upper bound across `cam1`, `failover`,
     `blind_or`, stereo `both`, and stereo `anchor - both`, plus pooled observability and real-phone
     delivery latencies from `delivery.csv`.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]

from live_eval_session import poisson_upper_95, summarize_session


def load_split_sessions(root: Path, split: str) -> list[dict]:
    split_dir = Path(root) / split
    if not split_dir.is_dir():
        return []
    sessions = []
    for folder in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        meta_path = folder / 'session_meta.json'
        log_path = folder / 'log_su_kien.csv'
        label_path = folder / 'nhan.csv'
        if not (meta_path.is_file() and log_path.is_file() and label_path.is_file()):
            continue
        meta = json.loads(meta_path.read_text(encoding='utf-8'))
        log = pd.read_csv(log_path, keep_default_na=True)
        for col in ('reason_both', 'reason_anchor', 'reason1', 'reason2', 'mode', 'obs1', 'obs2'):
            if col in log.columns:
                log[col] = log[col].fillna('')
        labels = pd.read_csv(label_path, keep_default_na=True)
        delivery_path = folder / 'delivery.csv'
        delivery = pd.read_csv(delivery_path) if delivery_path.is_file() else None
        sessions.append(dict(folder=folder, meta=meta, log=log, labels=labels, delivery=delivery))
    return sessions


def audit_sessions(root: Path, split: str, sessions: list[dict]) -> dict:
    """Check subject disjointness against the opposite split, consent/blindness, and frozen hashes."""
    other_split = 'dev' if split == 'test' else 'test'
    other_sessions = load_split_sessions(root, other_split)
    this_subjects = {str(s['meta'].get('subject', '')).strip() for s in sessions if s['meta'].get('subject')}
    other_subjects = {str(s['meta'].get('subject', '')).strip() for s in other_sessions if s['meta'].get('subject')}
    overlap = sorted(this_subjects & other_subjects)

    unconsented = [s['meta'].get('session_id', s['folder'].name) for s in sessions
                   if s['meta'].get('kind') == 'adult' and not s['meta'].get('consent_confirmed')]
    unblinded = [s['meta'].get('session_id', s['folder'].name) for s in sessions
                 if not s['meta'].get('blind', True)]

    hash_keys = ('code_sha256', 'config_sha256', 'classifier_sha256', 'detector_sha256')
    unique_hashes = {}
    for key in hash_keys:
        vals = sorted({str((s['meta'].get('provenance') or {}).get(key, '')) for s in sessions})
        unique_hashes[key] = vals
    provenance_consistent = all(len(v) <= 1 for v in unique_hashes.values())

    issues = []
    if overlap:
        issues.append(f'subject overlap between {split} and {other_split}: {overlap}')
    if unconsented:
        issues.append(f'adult sessions missing consent_confirmed: {unconsented}')
    if unblinded:
        issues.append(f'sessions recorded without blind labeling: {unblinded}')
    if not provenance_consistent:
        issues.append('provenance hashes differ across sessions in this split (config/code/model not frozen)')

    return dict(
        split=split,
        sessions=len(sessions),
        subjects=sorted(this_subjects),
        subject_count=len(this_subjects),
        subject_overlap_with_other_split=overlap,
        unconsented_sessions=unconsented,
        unblinded_sessions=unblinded,
        provenance_consistent=provenance_consistent,
        provenance_hashes=unique_hashes,
        audit_ok=len(issues) == 0,
        issues=issues,
    )


def pool_split(root: Path, split: str, *, min_level: int = 2, tol_s: float = 0.5) -> dict:
    sessions = load_split_sessions(root, split)
    audit = audit_sessions(root, split, sessions)
    if not sessions:
        return dict(audit=audit, pooled=None, by_condition={}, sessions=[])

    per_session = []
    stream_acc = {
        name: dict(danger_events=0, danger_detected=0, negative_min=0.0, false_alerts=0)
        for name in ('cam1', 'failover', 'blind_or')
    }
    cond_acc: dict[str, dict] = {}
    stereo_acc = dict(
        both_false_fixed=0, both_false_new=0, both_danger_lost=0, both_near_mouth_danger_lost=0,
        anchor_extra_fixed=0, anchor_extra_new=0, anchor_extra_danger_lost=0, opportunities=0,
    )
    total_frames = 0
    cam1_obs = cam2_obs = union_obs = cam1_unobs = b_rescued = 0
    seen_all, acked_all = [], []
    alerts_sent = 0
    total_duration_s = 0.0

    for item in sessions:
        meta = item['meta']
        summ = summarize_session(item['log'], item['labels'], item['delivery'], min_level=min_level, tol_s=tol_s)
        sid = meta.get('session_id', item['folder'].name)
        cond = str(meta.get('condition') or 'unspecified')
        per_session.append(dict(session_id=sid, subject=meta.get('subject', ''), condition=cond,
                                two_camera=bool(meta.get('two_camera')), summary=summ))
        total_duration_s += float(summ.get('duration_s', 0.0))

        log = item['log']
        n = len(log)
        if n:
            total_frames += n
            o1 = log['obs1'].astype(str)
            o2 = log['obs2'].astype(str) if 'obs2' in log.columns else pd.Series(['unobservable'] * n)
            cam1_obs += int((o1 == 'observable').sum())
            cam2_obs += int((o2 == 'observable').sum())
            union_obs += int(((o1 == 'observable') | (o2 == 'observable')).sum())
            cam1_unobs += int((o1 == 'unobservable').sum())
            if 'b_rescued_unobservable' in log.columns:
                b_rescued += int(log['b_rescued_unobservable'].sum())

        for name, st in (summ.get('streams') or {}).items():
            acc = stream_acc[name]
            acc['danger_events'] += int(st['danger_events'])
            acc['danger_detected'] += int(st['danger_detected'])
            acc['negative_min'] += float(st['negative_min'])
            acc['false_alerts'] += int(st['false_alerts'])

        # Condition-level tracking on failover stream (primary 2-cam stream)
        fo = (summ.get('streams') or {}).get('failover')
        if fo:
            ca = cond_acc.setdefault(cond, dict(sessions=0, danger_events=0, danger_detected=0, negative_min=0.0, false_alerts=0))
            ca['sessions'] += 1
            ca['danger_events'] += int(fo['danger_events'])
            ca['danger_detected'] += int(fo['danger_detected'])
            ca['negative_min'] += float(fo['negative_min'])
            ca['false_alerts'] += int(fo['false_alerts'])

        ev = summ.get('stereo_events')
        if ev:
            stereo_acc['both_false_fixed'] += int(ev['both']['false_fixed'])
            stereo_acc['both_false_new'] += int(ev['both']['false_new'])
            stereo_acc['both_danger_lost'] += int(ev['both']['danger_lost'])
            stereo_acc['both_near_mouth_danger_lost'] += int(ev['both'].get('near_mouth_danger_lost', 0))
            delta = ev.get('anchor_delta') or {}
            stereo_acc['anchor_extra_fixed'] += int(delta.get('extra_false_fixed', 0))
            stereo_acc['anchor_extra_new'] += int(delta.get('extra_false_new', 0))
            stereo_acc['anchor_extra_danger_lost'] += int(delta.get('extra_danger_lost', 0))
            stereo_acc['opportunities'] += int(ev.get('opportunities', 0))

        if item['delivery'] is not None and len(item['delivery']):
            alerts_sent += int(len(item['delivery']))
            seen_all.extend(pd.to_numeric(item['delivery'].get('seen_after_s'), errors='coerce').dropna().tolist())
            acked_all.extend(pd.to_numeric(item['delivery'].get('acked_after_s'), errors='coerce').dropna().tolist())

    def _finalize_stream(acc: dict) -> dict:
        neg_h = acc['negative_min'] / 60.0
        de, dd, fa = acc['danger_events'], acc['danger_detected'], acc['false_alerts']
        return dict(
            danger_events=de,
            danger_detected=dd,
            recall=round(dd / de, 4) if de else None,
            negative_min=round(acc['negative_min'], 2),
            negative_hours=round(neg_h, 3),
            false_alerts=fa,
            fa_per_hour=round(fa / neg_h, 2) if neg_h > 0 else None,
            fa_per_hour_upper95=poisson_upper_95(fa, neg_h) if neg_h > 0 else None,
        )

    pooled_streams = {name: _finalize_stream(acc) for name, acc in stream_acc.items()}
    by_condition = {cond: dict(sessions=acc['sessions'], **_finalize_stream(acc)) for cond, acc in sorted(cond_acc.items())}

    observability = dict(
        total_frames=total_frames,
        cam1_observable_pct=round(100.0 * cam1_obs / max(1, total_frames), 1),
        cam2_observable_pct=round(100.0 * cam2_obs / max(1, total_frames), 1),
        union_observable_pct=round(100.0 * union_obs / max(1, total_frames), 1),
        cam1_unobservable_frames=cam1_unobs,
        b_rescued_frames=b_rescued,
    )
    phone = dict(
        alerts_sent=alerts_sent,
        seen_count=len(seen_all),
        seen_p50_s=round(float(np.percentile(seen_all, 50)), 2) if seen_all else None,
        seen_p90_s=round(float(np.percentile(seen_all, 90)), 2) if seen_all else None,
        acked_count=len(acked_all),
        acked_p50_s=round(float(np.percentile(acked_all, 50)), 2) if acked_all else None,
        acked_p90_s=round(float(np.percentile(acked_all, 90)), 2) if acked_all else None,
    )
    stereo_acc['anchor_net_extra_fixed'] = stereo_acc['anchor_extra_fixed'] - stereo_acc['anchor_extra_new']

    return dict(
        audit=audit,
        pooled=dict(
            duration_min=round(total_duration_s / 60.0, 2),
            observability=observability,
            streams=pooled_streams,
            stereo=stereo_acc,
            phone_delivery=phone,
        ),
        by_condition=by_condition,
        sessions=per_session,
    )


def format_pooled_markdown(report: dict) -> str:
    audit = report['audit']
    pooled = report['pooled']
    lines = [
        f"# Báo cáo gộp kiểm thử đời thực — Tập `{audit['split']}`",
        '',
        f"- Số phiên: **{audit['sessions']}** | Số chủ thể độc lập: **{audit['subject_count']}** (`{', '.join(audit['subjects'])}`)",
        f"- Kiểm toán tính hợp lệ: **{'ĐẠT' if audit['audit_ok'] else 'CÓ CẢNH BÁO'}**",
    ]
    if audit['issues']:
        for issue in audit['issues']:
            lines.append(f"  - **Cảnh báo:** {issue}")
    if not pooled:
        lines.append('\n*(Chưa có phiên nào được ghi nhận trong tập này.)*')
        return '\n'.join(lines)

    obs = pooled['observability']
    lines += [
        f"- Tổng thời lượng ghi nhận: **{pooled['duration_min']} phút** ({obs['total_frames']} khung)",
        '',
        '## 1. Độ phủ quan sát gộp (1 cam vs 2 cam)',
        f"- Cam 1 `observable`: **{obs['cam1_observable_pct']}%** | Cam 2: **{obs['cam2_observable_pct']}%** | Hợp nhất 2 cam: **{obs['union_observable_pct']}%**",
        f"- Khung Cam 1 `unobservable` được Cam 2 cứu: **{obs['b_rescued_frames']} / {obs['cam1_unobservable_frames']}**",
        '',
        '## 2. Kết quả gộp theo chế độ cảnh báo (mức NGUY HIỂM)',
        '| Chế độ | Dương tính | Recall | Giờ âm tính | Báo nhầm | FA/giờ | Cận trên 95% FA/giờ |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for name, st in pooled['streams'].items():
        rec = f"{st['recall'] * 100:.1f}%" if st['recall'] is not None else '—'
        fa = f"{st['fa_per_hour']:.2f}" if st['fa_per_hour'] is not None else '—'
        up = f"{st['fa_per_hour_upper95']:.2f}" if st['fa_per_hour_upper95'] is not None else '—'
        lines.append(f"| `{name}` | {st['danger_detected']}/{st['danger_events']} | {rec} | {st['negative_hours']} | {st['false_alerts']} | {fa} | {up} |")

    st_ev = pooled['stereo']
    lines += [
        '',
        '## 3. Tác động kiểm tra hình học Stereo (gộp toàn tập)',
        f"- Nhánh `both`: sửa **{st_ev['both_false_fixed']}** báo nhầm (mới {st_ev['both_false_new']}), mất **{st_ev['both_danger_lost']}** ca nguy hiểm (riêng gần miệng: {st_ev['both_near_mouth_danger_lost']})",
        f"- Tăng thêm `anchor − both`: ròng **{st_ev['anchor_net_extra_fixed']}** báo nhầm, mất thêm **{st_ev['anchor_extra_danger_lost']}** ca nguy hiểm (cơ hội B mất miệng: {st_ev['opportunities']})",
    ]

    if report['by_condition']:
        lines += [
            '',
            '## 4. Phân rã theo điều kiện môi trường (nhánh `failover`)',
            '| Điều kiện | Số phiên | Dương tính | Recall | Phút âm tính | Báo nhầm | FA/giờ |',
            '|---|---:|---:|---:|---:|---:|---:|',
        ]
        for cond, st in report['by_condition'].items():
            rec = f"{st['recall'] * 100:.1f}%" if st['recall'] is not None else '—'
            fa = f"{st['fa_per_hour']:.2f}" if st['fa_per_hour'] is not None else '—'
            lines.append(f"| `{cond}` | {st['sessions']} | {st['danger_detected']}/{st['danger_events']} | {rec} | {st['negative_min']} | {st['false_alerts']} | {fa} |")

    ph = pooled['phone_delivery']
    if ph['alerts_sent']:
        lines += [
            '',
            '## 5. Giao nhận cảnh báo điện thoại thật (`delivery.csv`)',
            f"- Đã gửi: **{ph['alerts_sent']}** | Hiện trên điện thoại: **{ph['seen_count']}** (p50 `{ph['seen_p50_s']} s`, p90 `{ph['seen_p90_s']} s`) | Người chăm sóc xác nhận: **{ph['acked_count']}** (p50 `{ph['acked_p50_s']} s`, p90 `{ph['acked_p90_s']} s`)",
        ]
    lines.append('')
    return '\n'.join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--root', type=Path, default=Path('outputs/live_eval'))
    ap.add_argument('--split', choices=['dev', 'test'], required=True)
    ap.add_argument('--min-level', type=int, default=2)
    ap.add_argument('--tol-s', type=float, default=0.5)
    ap.add_argument('--out', type=Path, help='output folder (default: <root>/<split>_report)')
    args = ap.parse_args()

    report = pool_split(args.root, args.split, min_level=args.min_level, tol_s=args.tol_s)
    out_dir = args.out or (args.root / f'{args.split}_report')
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / 'pooled_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    md = format_pooled_markdown(report)
    (out_dir / 'pooled_report.md').write_text(md, encoding='utf-8')
    print(md)
    print(f'Wrote {out_dir / "pooled_report.md"}')


if __name__ == '__main__':
    main()
