"""Score the two-camera trials and fill the pass/fail sheet of 27/12.

    python scripts/score_two_cameras.py plan   --out outputs/25 --seed 25      # shuffled trials + templates
    python scripts/score_two_cameras.py pairs  --out outputs/25                # after the near/far run
    python scripts/score_two_cameras.py faults --out outputs/25
    python scripts/score_two_cameras.py events --out outputs/26
    python scripts/score_two_cameras.py sheet  --root outputs                  # -> outputs/27/phieu.md

Files are never overwritten: move or rename an old result to score again.
plan writes nhan_kin.csv (near/far order: only the person placing the object opens it, and fills in
distance_mm by ruler), nhan_loi.csv, and outputs/nguong.json (pass levels: fill in BEFORE measuring).
"""
import argparse
import datetime
import json
import math
from pathlib import Path

import pandas as pd

from childsafe.evaluation import two_camera as tc


def read(path):
    if not path.exists():
        raise SystemExit(f'missing {path}')
    return pd.read_csv(path, keep_default_na=True)


def log_of(path):
    log = read(path)
    for c in ('reason_both', 'reason_anchor', 'reason1', 'mode'):
        log[c] = log[c].fillna('')
    return log


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, 'x', encoding='utf-8-sig' if path.suffix == '.csv' else 'utf-8', newline='') as fh:
        if isinstance(data, pd.DataFrame):
            data.to_csv(fh, index=False)
        else:
            fh.write(data if isinstance(data, str) else json.dumps(data, ensure_ascii=False, indent=2))
    print(path)


def plan(a):
    targets = [a.out / 'nhan_kin.csv', a.out / 'nhan_loi.csv']
    for p in targets:
        if p.exists():
            raise SystemExit(f'{p} exists: a plan is made once')
    save(targets[0], tc.plan_trials(a.positions, a.orientations, a.repeats, a.seed))
    save(targets[1], pd.DataFrame([dict(trial=i, fault=f, note='') for i, f in enumerate(tc.FAULTS, 1)]))
    limits = a.out.parent / 'nguong.json'
    if not limits.exists():
        save(limits, tc.template_limits())
    print(f'{a.positions} x {a.orientations} x {a.repeats}: the person at the laptop must not open nhan_kin.csv')


def pairs(a):
    predictions = tc.predict_trials(log_of(a.out / 'log_cap.csv'), a.share)
    table, summary = tc.score_pairs(read(a.out / 'nhan_kin.csv'), predictions)
    save(a.out / 'du_doan.csv', predictions)
    save(a.out / 'cap_kiem_tra.csv', table)
    save(a.out / 'cap_tom_tat.json', {**summary, 'share': a.share})
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def faults(a):
    table = tc.score_faults(read(a.out / 'nhan_loi.csv'), tc.predict_trials(log_of(a.out / 'log_loi.csv'), a.share))
    save(a.out / 'loi.csv', table)
    print(table.to_string(index=False))


def events(a):
    log, labels = log_of(a.out / 'log_su_kien.csv'), read(a.out / 'nhan.csv')
    result = {}
    for name, level in (('nguy_hiem', 2), ('moi_muc', 1)):
        table, result[name] = tc.score_events(log, labels, min_level=level, tol_s=a.tol_s)
        save(a.out / ('quyet_dinh.csv' if level == 2 else 'quyet_dinh_moi_muc.csv'), table)
    save(a.out / 'su_kien_tom_tat.json', {**result, 'tol_s': a.tol_s})
    print(json.dumps(result, ensure_ascii=False, indent=2))


def sheet(a):
    limits_path = a.root / 'nguong.json'
    if not limits_path.exists():
        raise SystemExit(f'missing {limits_path} (run: plan)')
    lim = json.loads(limits_path.read_text(encoding='utf-8'))
    used = []

    def load(rel):
        p = a.root / rel
        if not p.exists():
            return None
        used.append(p)
        return json.loads(p.read_text(encoding='utf-8')) if p.suffix == '.json' else pd.read_csv(p)
    load_csv = load('23/tai.csv')
    if load_csv is None:
        load_csv = load('22/tai.csv')
    sync = load('23/dong_bo.csv')
    if sync is None:
        sync = load('22/dong_bo.csv')
    cal = load('23/sai_so.csv')
    pair, fault, event = load('25/cap_tom_tat.json'), load('25/loi.csv'), load('26/su_kien_tom_tat.json')
    v, m = a.variant, {}
    if load_csv is not None:
        ab = load_csv[load_csv['mode'] == 'AB']
        m['tai'] = dict(p90_gap_ms=tc.worst(ab, 'p90_gap_ms'), stale_pct=tc.worst(ab, 'stale_pct'))
    if sync is not None:
        measured = pd.to_numeric(sync['offset_ms'], errors='coerce').notna().all()
        sync_row = dict(p90_abs_gap_ms=tc.worst(sync, 'p90_abs_gap_ms') if measured else math.nan,
                        pair_pct=tc.worst(sync, 'pair_pct', largest=False))
        if 'raw_p90_abs_gap_ms' in sync.columns and measured:
            sync_row['_raw_p90_ms'] = tc.worst(sync, 'raw_p90_abs_gap_ms')
        if 'rejected_pct' in sync.columns:
            sync_row['_rejected_pct'] = tc.worst(sync, 'rejected_pct')
        m['dong_bo'] = sync_row
    if cal is not None:
        if a.layout:
            cal = cal[cal['layout'] == a.layout]
        elif cal['layout'].nunique() > 1:
            raise SystemExit(f"several layouts measured ({', '.join(sorted(cal['layout'].unique()))}): choose one with --layout")
        m['hieu_chuan'] = dict(px=tc.worst(cal, 'reproj_px'), mm=tc.worst(cal, 'error_mm'))
    if pair is not None:
        pv = pair[v]
        gan_xa = dict(pairs_correct=pv['pairs_correct'], near_vetoed=pv['near_vetoed'], _of=pair['pairs'])
        if 'pairs_discriminated' in pv:
            gan_xa['_discriminated'] = pv['pairs_discriminated']
            gan_xa['_unknown_near'] = pv['pairs_unknown_near']
        m['gan_xa'] = gan_xa
    if fault is not None:
        m['loi'] = {'pass': int(fault[f'pass_{v}'].sum()) if (fault['measured'] >= 1).all() else math.nan}
    if event is not None:
        e = event['nguy_hiem']
        delta = e.get('anchor_delta')
        if delta is not None:
            m['b_mat_mieng'] = dict(opportunities=e['opportunities'], danger_lost=delta['extra_danger_lost'],
                                    net_false_fixed=delta['net_extra_false_fixed'],
                                    _both_net_fixed=e['both']['false_fixed'] - e['both']['false_new'])
        else:
            m['b_mat_mieng'] = dict(opportunities=e['opportunities'], danger_lost=e[v]['danger_lost'],
                                    net_false_fixed=e[v]['false_fixed'] - e[v]['false_new'])
        m['do_tre'] = dict(added_ms_p90=e[v]['added_ms_p90'])
    names = dict(tai='1. Tải hai luồng', dong_bo='2. Đồng bộ', hieu_chuan='3. Hiệu chuẩn', gan_xa='4. Gần–xa trên giá',
                 loi='5. Xử lý thiếu bằng chứng', b_mat_mieng='6. Giá trị khi B mất miệng', do_tre='7. Độ trễ tăng thêm')
    show = lambda d: ', '.join(f'{k} = {x}' for k, x in d.items()) if d else '—'
    lines = ['# Phiếu đạt hoặc không đạt', '',
             f"Phiên bản được chấm: `{v}`. Mức chốt ngày: {lim['chot_ngay'] or '(chưa ghi)'}. "
             f"Xác nhận: {', '.join(lim['xac_nhan']) or '(chưa ghi)'}.", '',
             '| Tiêu chí | Mức chốt trước | Số đo | Kết quả |', '|---|---|---|---|']
    lines += [f'| {names[k]} | {show(lim[k])} | {show(m.get(k))} | {tc.judge(lim[k], m.get(k))} |' for k in names]
    early = [p for p in used if p.stat().st_mtime < limits_path.stat().st_mtime]
    if early:
        lines += ['', '**Cảnh báo:** nguong.json được sửa SAU khi có ' + ', '.join(p.name for p in early)
                  + '. Mức đạt phải chốt trước khi đo; hãy ghi lý do.']
    lines += ['', 'Bảng này chỉ so số đo với mức nhóm đã chốt. Khoa và Lâm chọn phương án và ghi vào quyet_dinh.md.', '']
    save(a.root / '27' / 'phieu.md', '\n'.join(lines))
    print('\n'.join(lines))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('plan'); s.set_defaults(run=plan)
    s.add_argument('--out', type=Path, required=True); s.add_argument('--seed', type=int, required=True)
    s.add_argument('--positions', nargs='+', default=['trai', 'giua', 'phai'])
    s.add_argument('--orientations', nargs='+', default=['doc', 'ngang']); s.add_argument('--repeats', type=int, default=2)
    for name, run in (('pairs', pairs), ('faults', faults)):
        s = sub.add_parser(name); s.set_defaults(run=run); s.add_argument('--out', type=Path, required=True)
        s.add_argument('--share', type=float, default=.5, help='share of frames needed for a decision (untuned)')
    s = sub.add_parser('events'); s.set_defaults(run=events)
    s.add_argument('--out', type=Path, required=True); s.add_argument('--tol-s', type=float, default=.5)
    s = sub.add_parser('sheet'); s.set_defaults(run=sheet)
    s.add_argument('--root', type=Path, default=Path('outputs')); s.add_argument('--variant', choices=tc.VARIANTS, default='both')
    s.add_argument('--layout')
    a = ap.parse_args(argv)
    a.run(a)


if __name__ == '__main__':
    main()
