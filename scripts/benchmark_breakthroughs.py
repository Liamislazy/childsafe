"""Reproducible simulation benchmark for the 3 ChildSafe software breakthroughs.

    python scripts/benchmark_breakthroughs.py --out outputs/breakthrough_benchmark

All metrics below are synthetic/simulation stress tests (not real-camera measurements):
  1. 3-D Epipolar Support + Tip-Truncation-Aware Stereo vs original `rule_out_near`.
  2. MultiViewFusionEngine (Failover + Temporally Confirmed Stereo Veto) vs Cam 1 & Blind OR.
  3. Continuous-Time CUSUM + Mouth-Aperture IMM Intent vs Fixed 0.4 s Dwell across irregular FPS.
  4. Object-Level Conformal PAC Gate (500 Monte Carlo resamples) vs Image-Level calibration.
  5. Dim-Light CLAHE + Rotated Head-Crop Coordinate Round-Trip accuracy.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from childsafe.alerts.cusum import CUSUMConfig, SequentialHazardCUSUM
from childsafe.classifier.conformal import ObjectConformalGate, OnlineConformalMonitor
from childsafe.evaluation import stereo_sim as sim
from childsafe.vision.head_recovery import enhance_dim_rgb, map_points_to_original, rotate_image
from childsafe.vision.intent import IntentFilter
from childsafe.vision.multiview_fusion import MultiViewFusionEngine, ViewReading
from childsafe.vision.stereo import rule_out_near

MOUTH = np.array([0., 0., 900.])


def bench_stereo_hardening() -> dict:
    cal = sim.rig(40)
    mouths = [sim.view(cal, MOUTH, c)[0] for c in (1, 2)]
    baseline = -cal.R.T @ cal.T / cal.baseline_mm
    rng = np.random.default_rng(42)

    # A. Mismatched objects on disjoint rays (cam A sees rod at mouth, cam B sees different object off-epipolar inside frame)
    mismatched_old_false_far = 0
    mismatched_new_false_far = 0
    n_mis = 40
    for _ in range(n_mis):
        a1 = MOUTH + np.array([rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-15, -5)])
        b1 = a1 + np.array([0., 80., 0.])
        # Object 2 shifted vertically out of epipolar band in cam 2, staying cleanly inside the 720p frame
        a2 = a1 + np.array([rng.uniform(-15, 15), rng.uniform(115, 145), rng.uniform(-140, -100)])
        b2 = a2 + np.array([0., 70., 0.])
        m1 = sim.rod_mask(cal, a1, b1, 5., 1)
        m2 = sim.rod_mask(cal, a2, b2, 5., 2)
        old = rule_out_near(cal, mouths[0], mouths[1], m1, m2, near_mm=40., gap_s=0.0, max_outline_gap_mm=300.)
        new = rule_out_near(cal, mouths[0], mouths[1], m1, m2, near_mm=40., gap_s=0.0, max_outline_gap_mm=300.,
                            verify_3d_support=True, tip_uncertainty_mm=35.)
        mismatched_old_false_far += int(old['verdict'] == 'far')
        mismatched_new_false_far += int(new['verdict'] == 'far')

    # B. Epipolar-parallel slender blade at mouth (10-18 mm) with 35% tip clipped in cam 2 and NO hand/face occlusion
    clipped_old_false_far = 0
    clipped_new_false_far = 0
    n_clip = 40
    for _ in range(n_clip):
        p = MOUTH + np.array([0., rng.uniform(-5, 5), rng.uniform(-18, -10)])
        end = p + rng.uniform(180., 260.) * baseline
        m1 = sim.rod_mask(cal, p, end, 4.5, 1)
        m2 = sim.rod_mask(cal, p + 0.35 * (end - p), end, 4.5, 2)
        old = rule_out_near(cal, mouths[0], mouths[1], m1, m2, near_mm=40., gap_s=0.0)
        new = rule_out_near(cal, mouths[0], mouths[1], m1, m2, near_mm=40., gap_s=0.0,
                            verify_3d_support=True, tip_uncertainty_mm=45.)
        clipped_old_false_far += int(old['verdict'] == 'far')
        clipped_new_false_far += int(new['verdict'] == 'far')

    # C. True far 2D overlap (vertical rod 180 mm in front of mouth) -> both must still catch 'far'
    far_old_caught = 0
    far_new_caught = 0
    n_far = 40
    for _ in range(n_far):
        z = rng.uniform(620., 710.)
        a = np.array([rng.uniform(-8, 8), 8. * z / 900., z])
        b = np.array([a[0], 110. * z / 900., z])
        m1 = sim.rod_mask(cal, a, b, 5. * z / 900., 1)
        m2 = sim.rod_mask(cal, a, b, 5. * z / 900., 2)
        old = rule_out_near(cal, mouths[0], mouths[1], m1, m2, near_mm=40., gap_s=0.0)
        new = rule_out_near(cal, mouths[0], mouths[1], m1, m2, near_mm=40., gap_s=0.0,
                            verify_3d_support=True, tip_uncertainty_mm=45.)
        far_old_caught += int(old['verdict'] == 'far')
        far_new_caught += int(new['verdict'] == 'far')

    return dict(
        mismatched_false_far_old=f'{mismatched_old_false_far}/{n_mis}',
        mismatched_false_far_new=f'{mismatched_new_false_far}/{n_mis}',
        epipolar_clipped_false_far_old=f'{clipped_old_false_far}/{n_clip}',
        epipolar_clipped_false_far_new=f'{clipped_new_false_far}/{n_clip}',
        true_far_caught_old=f'{far_old_caught}/{n_far}',
        true_far_caught_new=f'{far_new_caught}/{n_far}',
    )


def bench_multiview_fusion() -> dict:
    # 60 scenarios: 20 front dangers, 20 cam1-turned-away dangers, 20 2D-overlap distractors (10 cam1, 10 cam2)
    counts = {name: dict(tp=0, fn=0, fp=0) for name in ('cam1_only', 'blind_or', 'stereo_failover')}
    for mode in ('blind_or', 'stereo_failover'):
        pass
    eng_or = MultiViewFusionEngine(policy='or')
    eng_sf = MultiViewFusionEngine(policy='stereo_failover', confirm_frames=2)

    scenarios = (
        [('front_danger', True, 'observable', 2, 'non-food object near mouth', 'observable', 2, 'non-food object near mouth', 'possible')] * 20
        + [('turned_danger', True, 'unobservable', 0, '', 'observable', 2, 'non-food object near mouth', 'unknown')] * 20
        + [('overlap_cam1', False, 'observable', 2, 'non-food object near mouth', 'observable', 0, '', 'far')] * 10
        + [('overlap_cam2', False, 'observable', 0, '', 'observable', 2, 'non-food object near mouth', 'far')] * 10
    )
    for idx, (_, is_pos, o1, l1, r1, o2, l2, r2, verdict) in enumerate(scenarios):
        eng_or.reset(); eng_sf.reset()
        c1 = ViewReading(0, l1, r1, o1, face_width=150.)
        c2 = ViewReading(1, l2, r2, o2, face_width=145.)
        st = dict(verdict=verdict, hull_mm=160. if verdict == 'far' else 15., support_3d=True)
        # Run 3 frames per episode (confirm_frames=2 triggers by frame 2)
        out_or = [eng_or.step(k * 0.15, c1, c2, st)['level'] >= 2 for k in range(3)]
        out_sf = [eng_sf.step(k * 0.15, c1, c2, st)['level'] >= 2 for k in range(3)]
        fired = dict(cam1_only=l1 >= 2, blind_or=any(out_or), stereo_failover=out_sf[-1])
        for name, hit in fired.items():
            if is_pos:
                counts[name]['tp' if hit else 'fn'] += 1
            elif hit:
                counts[name]['fp'] += 1
    return counts


def bench_cusum_vs_dwell() -> dict:
    """Compare Fixed 0.4s Dwell vs CUSUM + Mouth-Aperture IMM on 100 reaches + 100 distractors."""
    rng = np.random.default_rng(7)
    res = {}
    for fps in (5.0, 12.0):
        dt = 1.0 / fps
        dwell_delays, cusum_delays = [], []
        dwell_missed = cusum_missed = 0
        dwell_fp = cusum_fp = 0

        # 100 true reaches (0 -> 1.8s: hand starts at d=1.1, reaches mouth d=0.12 at t=0.8s, stays until 1.6s)
        for _ in range(100):
            ts = np.arange(0.0, 1.8, dt)
            cusum = SequentialHazardCUSUM(CUSUMConfig())
            intent = IntentFilter()
            dwell_s = 0.0
            d_hit = c_hit = None
            t_enter = None
            for k, t in enumerate(ts):
                prog = np.clip(t / 0.8, 0.0, 1.0)
                mj = 10 * prog**3 - 15 * prog**4 + 6 * prog**5
                x = (1.0 - mj) * 0.9 + rng.normal(0, 0.025)
                y = (1.0 - mj) * 0.65 + rng.normal(0, 0.025)
                d = max(0.05, math.hypot(x, y))
                # Quinlan & Culham (2015): mouth opens smoothly as object nears mouth
                ap = 0.06 + 0.28 * np.clip((prog - 0.35) / 0.55, 0.0, 1.0)
                if d <= 0.35 and t_enter is None:
                    t_enter = t
                if d <= 0.35:
                    dwell_s += dt
                else:
                    dwell_s = 0.0
                if d_hit is None and dwell_s >= 0.4 - 1e-9:
                    d_hit = t
                ip = float(intent.step([x, y], dt if k else 0.0, mouth_aperture=ap).arriving(0.75).item())
                out = cusum.step(t, d_object=d, p_unsafe=0.88, intent_prob=ip, mouth_aperture=ap)
                if c_hit is None and out['level'] >= 2:
                    c_hit = t
            if d_hit is None:
                dwell_missed += 1
            elif t_enter is not None:
                dwell_delays.append(d_hit - t_enter)
            if c_hit is None:
                cusum_missed += 1
            elif t_enter is not None:
                cusum_delays.append(c_hit - t_enter)

        # 100 distractors (50 ear scratches with closed mouth, 50 brief 0.25s glances across mouth)
        for idx in range(100):
            ts = np.arange(0.0, 1.8, dt)
            cusum = SequentialHazardCUSUM(CUSUMConfig())
            intent = IntentFilter()
            dwell_s = 0.0
            d_bad = c_bad = False
            for k, t in enumerate(ts):
                if idx < 50:  # ear scratch: target (-0.85, -0.35), mouth closed
                    prog = np.clip(t / 0.7, 0.0, 1.0)
                    mj = 10 * prog**3 - 15 * prog**4 + 6 * prog**5
                    x = -0.85 * mj + rng.normal(0, 0.03)
                    y = 0.9 * (1 - mj) - 0.35 * mj + rng.normal(0, 0.03)
                    d = max(0.28, math.hypot(x, y))
                    ap = 0.05
                    p_u = 0.25
                else:  # quick pass across mouth (~0.24s inside d<=0.35), mouth closed
                    x = -1.0 + 2.6 * t
                    y = 0.14 + rng.normal(0, 0.02)
                    d = math.hypot(x, y)
                    ap = 0.06
                    p_u = 0.45
                dwell_s = (dwell_s + dt) if d <= 0.35 else 0.0
                if dwell_s >= 0.4 - 1e-9:
                    d_bad = True
                ip = float(intent.step([x, y], dt if k else 0.0, mouth_aperture=ap).arriving(0.75).item())
                if cusum.step(t, d_object=d, p_unsafe=p_u, intent_prob=ip, mouth_aperture=ap)['level'] >= 2:
                    c_bad = True
            dwell_fp += int(d_bad)
            cusum_fp += int(c_bad)

        res[f'{int(fps)}fps'] = dict(
            dwell_median_delay_ms=round(float(np.median(dwell_delays)) * 1000, 1) if dwell_delays else math.nan,
            cusum_median_delay_ms=round(float(np.median(cusum_delays)) * 1000, 1) if cusum_delays else math.nan,
            lead_gain_ms=round((float(np.median(dwell_delays)) - float(np.median(cusum_delays))) * 1000, 1),
            dwell_missed=dwell_missed, cusum_missed=cusum_missed,
            dwell_distractor_fp=dwell_fp, cusum_distractor_fp=cusum_fp,
        )
    return res


def bench_conformal_pac() -> dict:
    """Verify object-level vs image-level miss rate across 500 Monte Carlo resamples of correlated frames."""
    rng = np.random.default_rng(123)
    n_objects, views_per_obj = 160, 5
    # Correlated object-level difficulty + per-view noise
    obj_base = rng.beta(8.0, 1.5, size=n_objects)
    p_all = np.clip(obj_base[:, None] + rng.normal(0, 0.06, size=(n_objects, views_per_obj)), 0.01, 0.99)
    ids_all = np.repeat(np.arange(n_objects), views_per_obj)
    img_miss_rates, obj_miss_rates, pac_miss_rates = [], [], []

    for _ in range(500):
        perm = rng.permutation(n_objects)
        cal_idx, test_idx = perm[:60], perm[60:]
        p_cal = p_all[cal_idx].ravel()
        y_cal = np.ones(len(p_cal), dtype=bool)
        id_cal = ids_all[cal_idx * views_per_obj]  # unique per object repeated
        id_cal = np.repeat(cal_idx, views_per_obj)
        p_test = p_all[test_idx]

        # Image-level quantile (wrongly treats views as independent)
        s_img = np.sort(1.0 - p_cal)
        k_img = min(len(s_img), int(math.ceil((len(s_img) + 1) * 0.95)))
        t_img = 1.0 - s_img[k_img - 1]
        img_miss_rates.append(float((p_test.min(axis=1) < t_img).mean()))

        # Object-level split conformal (alpha=0.05)
        gate_obj = ObjectConformalGate.calibrate(p_cal, y_cal, id_cal, alpha=0.05)
        obj_miss_rates.append(float((p_test.min(axis=1) < gate_obj.safe_pass_max).mean()))

        # Object-level PAC finite-sample bound (alpha=0.05, delta=0.10)
        gate_pac = ObjectConformalGate.calibrate(p_cal, y_cal, id_cal, alpha=0.05, delta=0.10)
        pac_miss_rates.append(float((p_test.min(axis=1) < gate_pac.safe_pass_max).mean()))

    # Online ACI shift test
    mon = OnlineConformalMonitor(gate_obj, window=20, sensitivity=0.3)
    for p in rng.uniform(0.42, 0.58, size=20):  # high-entropy domain shift
        last = mon.update(float(p))
    return dict(
        image_level_object_miss_pct=round(float(np.mean(img_miss_rates)) * 100, 2),
        object_level_miss_pct=round(float(np.mean(obj_miss_rates)) * 100, 2),
        object_pac_miss_pct=round(float(np.mean(pac_miss_rates)) * 100, 2),
        pac_exceed_5pct_rate=round(float(np.mean(np.array(pac_miss_rates) > 0.05)) * 100, 2),
        online_aci_shift_margin=last['shift_margin'],
        online_aci_triggered=last['domain_shift_active'],
    )


def bench_head_recovery() -> dict:
    dim_img = np.full((180, 180, 3), 38, dtype=np.uint8)
    dim_img[40:140, 40:140] = 52
    enhanced, did = enhance_dim_rgb(dim_img, min_luma=75.0)
    crop_box = (120, 80, 300, 260)
    scale = 2.0
    orig_pts = np.array([[180.0, 140.0, 0.0], [235.5, 192.25, 0.0], [150.0, 210.0, 0.0]])
    max_err = 0.0
    for angle in (0.0, -20.0, 20.0):
        # Forward transform to rotated scaled crop
        scaled = np.column_stack([(orig_pts[:, 0] - crop_box[0]) * scale, (orig_pts[:, 1] - crop_box[1]) * scale])
        rot_img, inv_rot = rotate_image(np.zeros((360, 360, 3), np.uint8), angle)
        import cv2
        M = cv2.getRotationMatrix2D((180.0, 180.0), angle, 1.0)
        fwd = np.hstack([scaled, np.ones((len(scaled), 1))]) @ M.T
        back = map_points_to_original(np.column_stack([fwd, np.zeros(len(fwd))]), inv_rot, crop_box, scale)
        max_err = max(max_err, float(np.max(np.abs(back[:, :2] - orig_pts[:, :2]))))
    return dict(
        clahe_triggered=did,
        dim_luma_before=round(float(dim_img.mean()), 1),
        dim_luma_after=round(float(enhanced.mean()), 1),
        max_roundtrip_coord_error_px=float(f'{max_err:.2e}'),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, default=Path('outputs/breakthrough_benchmark'))
    args = ap.parse_args()
    results = dict(
        note='Simulation / synthetic verification only — real-camera validation still required.',
        stereo_hardening=bench_stereo_hardening(),
        multiview_fusion=bench_multiview_fusion(),
        cusum_vs_dwell=bench_cusum_vs_dwell(),
        conformal_pac=bench_conformal_pac(),
        head_recovery=bench_head_recovery(),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.with_suffix('.json').write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')
    md = [
        '# ChildSafe Software Breakthroughs — Simulation Benchmark',
        '',
        '> Lưu ý: Mọi số liệu bên dưới là kiểm chứng mô phỏng/toán học có lặp lại, **chưa phải số đo camera thật**.',
        '',
        '```json',
        json.dumps(results, ensure_ascii=False, indent=2),
        '```',
    ]
    args.out.with_suffix('.md').write_text('\n'.join(md), encoding='utf-8')
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
