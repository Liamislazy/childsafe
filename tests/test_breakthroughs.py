"""Rigorous unit tests for ChildSafe's 3 software breakthroughs."""
import math
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from childsafe.alerts.cusum import CUSUMConfig, SequentialHazardCUSUM, calibrate_threshold_for_arl
from childsafe.classifier.conformal import ObjectConformalGate, OnlineConformalMonitor, pac_order_index
from childsafe.evaluation import stereo_sim as sim
from childsafe.vision.geometry import GeometryExtractor, face_measures
from childsafe.vision.head_recovery import enhance_dim_rgb, map_points_to_original, recover_face_in_person_box, rotate_image
from childsafe.vision.intent import IntentFilter
from childsafe.vision.multiview_fusion import MultiViewFusionEngine, ViewReading
from childsafe.vision.people import detect_person
from childsafe.vision.stereo import epipolar_axis_alignment, has_3d_support, rule_out_near
from childsafe.web.two_cameras import together

MOUTH = np.array([0., 0., 900.])


def test_stereo_3d_support_blocks_mismatched_empty_hull_false_far():
    cal = sim.rig(40)
    mouths = [sim.view(cal, MOUTH, c)[0] for c in (1, 2)]
    a1 = MOUTH + np.array([0., 0., -10.])
    b1 = a1 + np.array([0., 80., 0.])
    # Cam 2 sees a completely different object vertically shifted outside epipolar band (strictly inside frame)
    a2 = a1 + np.array([0., 130., -120.])
    b2 = a2 + np.array([0., 70., 0.])
    m1 = sim.rod_mask(cal, a1, b1, 5., 1)
    m2 = sim.rod_mask(cal, a2, b2, 5., 2)

    sup = has_3d_support(cal, m1, m2)
    assert sup['supported'] is False
    old = rule_out_near(cal, mouths[0], mouths[1], m1, m2, near_mm=40., gap_s=0.0,
                        max_outline_gap_mm=300., verify_3d_support=False)
    assert old['verdict'] == 'far'  # old empty-hull loophole!
    res = rule_out_near(cal, mouths[0], mouths[1], m1, m2, near_mm=40., gap_s=0.0,
                        max_outline_gap_mm=300., verify_3d_support=True)
    assert res['verdict'] == 'unknown' and '3-D intersection' in res['reason']


def test_stereo_epipolar_tip_margin_blocks_clipped_blade_while_keeping_true_far():
    cal = sim.rig(40)
    mouths = [sim.view(cal, MOUTH, c)[0] for c in (1, 2)]
    baseline = -cal.R.T @ cal.T / cal.baseline_mm
    p = MOUTH + np.array([0., 0., -12.])
    end = p + 220. * baseline
    m1 = sim.rod_mask(cal, p, end, 4.5, 1)
    m2_clipped = sim.rod_mask(cal, p + 0.35 * (end - p), end, 4.5, 2)

    align = epipolar_axis_alignment(cal, m2_clipped, mouths[0])
    assert align > 0.75
    hardened = rule_out_near(cal, mouths[0], mouths[1], m1, m2_clipped, near_mm=40., gap_s=0.0,
                             verify_3d_support=True, tip_uncertainty_mm=45.)
    assert hardened['verdict'] == 'possible' and hardened['tip_pad_mm'] > 30.

    # True far perpendicular rod at 200 mm in front of mouth still cleanly ruled out as 'far'
    z = 660.
    a_far = np.array([0., 8. * z / 900., z])
    b_far = np.array([0., 110. * z / 900., z])
    mf1, mf2 = sim.rod_mask(cal, a_far, b_far, 5., 1), sim.rod_mask(cal, a_far, b_far, 5., 2)
    far_res = rule_out_near(cal, mouths[0], mouths[1], mf1, mf2, near_mm=40., gap_s=0.0,
                            verify_3d_support=True, tip_uncertainty_mm=45.)
    assert far_res['verdict'] == 'far' and far_res['support_3d'] is True


def test_multiview_fusion_rescues_turned_away_vetoes_overlap_and_never_vetoes_held_sharp():
    eng = MultiViewFusionEngine(policy='stereo_failover', confirm_frames=2, confirm_window_s=0.5)
    # 1. Cam 1 unobservable (head turned), cam 2 detects danger -> failover rescues!
    r1 = eng.step(1.0, ViewReading(0, 0, '', 'unobservable'),
                  ViewReading(1, 2, 'non-food object near mouth', 'observable', 150.))
    assert r1['level'] == 2 and r1['failover_used'] is True

    # 2. Both observable, cam 1 has 2D overlap FA; 1st 'far' frame is NOT enough, 2nd confirms veto
    eng.reset()
    c1 = ViewReading(0, 2, 'non-food object near mouth', 'observable', 150.)
    c2 = ViewReading(1, 0, '', 'observable', 145.)
    far_st = dict(verdict='far', hull_mm=160., support_3d=True)
    first = eng.step(2.0, c1, c2, far_st)
    second = eng.step(2.15, c1, c2, far_st)
    assert first['level'] == 2 and first['vetoed_2d_overlap'] is False
    assert second['level'] == 0 and second['vetoed_2d_overlap'] is True

    # 3. Held knife in hand is NEVER vetoed even with confirmed 'far'
    held = ViewReading(0, 2, 'knife or scissors held in hand', 'observable', 150.)
    r_sharp = eng.step(2.30, held, c2, far_st)
    assert r_sharp['level'] == 2 and r_sharp['vetoed_2d_overlap'] is False

    # 4. Demo together(policy='failover') avoids blind OR when both judge cleanly
    v1 = dict(level=0, level_name='normal', reason='', green=True, observation='observable', caregiver_action='',
              people=[dict(ignored_adult=False, level=0, face=True, image_observation='observable')])
    v2 = dict(level=2, level_name='danger', reason='non-food object near mouth', green=False, observation='observable',
              caregiver_action='check', people=[dict(ignored_adult=False, level=2, face=True, image_observation='observable')])
    assert together([v1, v2], policy='or')['level'] == 2
    assert together([v1, v2], policy='failover')['level'] == 0


def test_geometry_mouth_aperture_and_intent_physiological_boost():
    face_closed = np.zeros((478, 3), dtype=float)
    face_closed[234], face_closed[454] = [100., 200., 0.], [200., 200., 0.]
    face_closed[33], face_closed[133] = [120., 170., 0.], [140., 170., 0.]
    face_closed[362], face_closed[263] = [160., 170., 0.], [180., 170., 0.]
    face_closed[78], face_closed[308] = [130., 220., 0.], [170., 220., 0.]
    face_closed[13], face_closed[14] = [150., 219., 0.], [150., 221., 0.]  # gap = 2 / 40 = 0.05

    face_open = face_closed.copy()
    face_open[13], face_open[14] = [150., 212., 0.], [150., 228., 0.]      # gap = 16 / 40 = 0.40

    m_closed, m_open = face_measures(face_closed), face_measures(face_open)
    assert m_closed['mouth_aperture'] == pytest.approx(0.05)
    assert m_open['mouth_aperture'] == pytest.approx(0.40)

    ext = GeometryExtractor()
    f = ext(SimpleNamespace(t=0.5, face=face_open, hands=[]))
    assert f['mouth_aperture'] == pytest.approx(0.40)

    # Same ambiguous trajectory toward face: open mouth gives higher mouth-arrival probability than closed mouth
    f_open = IntentFilter()
    f_closed = IntentFilter()
    pts = [[0.9, 0.6], [0.65, 0.42], [0.42, 0.25], [0.25, 0.14]]
    for k, pt in enumerate(pts):
        f_open.step(pt, 0.1 if k else 0.0, mouth_aperture=0.35)
        f_closed.step(pt, 0.1 if k else 0.0, mouth_aperture=0.05)
    assert float(f_open.arriving(0.75).item()) > float(f_closed.arriving(0.75).item())


def test_cusum_detects_reach_drains_on_stereo_far_and_calibrates_arl():
    cusum = SequentialHazardCUSUM(CUSUMConfig())
    # Fast dangerous reach with open mouth triggers DANGER in <= 0.4 s
    hit_t = None
    for k in range(10):
        t = k * 0.1
        d = max(0.08, 0.65 - 0.9 * t)
        out = cusum.step(t, d_object=d, p_unsafe=0.92, intent_prob=0.85, mouth_aperture=0.32)
        if out['level'] == 2 and hit_t is None:
            hit_t = t
    assert hit_t is not None and hit_t <= 0.6

    # Confirmed 3-D stereo 'far' smoothly drains CUSUM back down to NORMAL
    for k in range(10, 14):
        out = cusum.step(k * 0.1, d_object=0.12, p_unsafe=0.92, stereo_verdict='far')
    assert out['level'] == 0 and out['cusum_stat'] < 0.5

    # ARL calibration selects minimal h* meeting FA/hour budget
    h = calibrate_threshold_for_arl([np.array([0.3, 0.9]), np.array([0.2, 1.4]), np.array([0.1, 0.6])],
                                    negative_hours=2.0, max_fa_per_hour=0.5, margin=0.05)
    assert h == pytest.approx(0.95)


def test_object_conformal_pac_and_online_domain_shift_monitor(tmp_path):
    rng = np.random.default_rng(0)
    # 50 unsafe objects x 4 views each; worst view per object is lower than mean
    p_unsafe, y_unsafe, obj_ids = [], [], []
    for obj in range(50):
        base = rng.uniform(0.65, 0.98)
        for v in range(4):
            p_unsafe.append(base - 0.08 * (v == 0))
            y_unsafe.append(True)
            obj_ids.append(f'obj_{obj}')

    gate_split = ObjectConformalGate.calibrate(p_unsafe, y_unsafe, obj_ids, alpha=0.05)
    gate_pac = ObjectConformalGate.calibrate(p_unsafe, y_unsafe, obj_ids, alpha=0.05, delta=0.10)
    assert gate_pac.safe_pass_max <= gate_split.safe_pass_max
    assert pac_order_index(50, 0.05, 0.10) >= 49

    save_path = tmp_path / 'conformal.json'
    gate_pac.save(save_path)
    loaded = ObjectConformalGate.load(save_path)
    assert loaded.safe_pass_max == gate_pac.safe_pass_max

    # Online ACI tightens safe threshold when high-entropy shift arrives
    gate_loose = ObjectConformalGate(alpha=0.05, delta=None, n_unsafe_objects=50, quantile_score=0.70,
                                     safe_pass_max=0.30, danger_min=0.60, baseline_entropy=0.20)
    mon = OnlineConformalMonitor(gate_loose, window=15, sensitivity=0.4)
    for _ in range(15):
        res = mon.update(0.50)  # maximum binary entropy (~0.693 >> 0.20)
    assert res['domain_shift_active'] is True and res['effective_safe_max'] < 0.20


def test_head_recovery_roundtrip_clahe_and_people_integration():
    dim = np.full((120, 120, 3), 35, dtype=np.uint8)
    dim[30:90, 30:90] = 55
    enh, did = enhance_dim_rgb(dim, min_luma=75.0)
    assert did is True and float(enh.mean()) > float(dim.mean())

    bright = np.full((120, 120, 3), 180, dtype=np.uint8)
    _, did_b = enhance_dim_rgb(bright, min_luma=75.0)
    assert did_b is False

    # Exact coordinate roundtrip through crop + scale + rotation (-20 deg)
    crop_box = (100, 60, 260, 220)
    scale = 2.0
    orig = np.array([[150.0, 110.0, 0.0], [210.0, 175.0, 0.0]])
    scaled = np.column_stack([(orig[:, 0] - crop_box[0]) * scale, (orig[:, 1] - crop_box[1]) * scale])
    _, inv = rotate_image(np.zeros((320, 320, 3), np.uint8), -20.0)
    M = cv2.getRotationMatrix2D((160.0, 160.0), -20.0, 1.0)
    fwd = np.hstack([scaled, np.ones((len(scaled), 1))]) @ M.T
    recovered = map_points_to_original(np.column_stack([fwd, np.zeros(len(fwd))]), inv, crop_box, scale)
    assert np.max(np.abs(recovered[:, :2] - orig[:, :2])) < 1e-6

    # Wired into detect_person when head_recovery=True
    class _FakeDetector:
        calls = 0
        def detect(self, img, t):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(t=t, face=None, hands=[], handedness=[])
            pts = np.full((478, 3), 0.0)
            pts[:, 0] = img.shape[1] * 0.5
            pts[:, 1] = img.shape[0] * 0.5
            return SimpleNamespace(t=t, face=pts, hands=[], handedness=[])

    rgb = np.full((720, 1280, 3), 40, dtype=np.uint8)
    lm = detect_person(_FakeDetector(), rgb, (400, 100, 700, 600), 1.0,
                       {'zoom': False, 'head_recovery': True, 'head_recovery_angles': (0.0,)})
    assert lm.face is not None and lm.head_recovery_found is True
    assert 400 <= lm.face[:, 0].mean() <= 700 and 100 <= lm.face[:, 1].mean() <= 600


def test_alert_processor_opt_in_cusum_and_conformal_gate(tmp_path):
    from childsafe.alerts.processor import AlertProcessor
    from childsafe.config import load_config

    gate = ObjectConformalGate(alpha=0.05, delta=0.05, n_unsafe_objects=50, quantile_score=0.88,
                               safe_pass_max=0.12, danger_min=0.60, baseline_entropy=0.20)
    gate_path = tmp_path / 'conformal_gate.json'
    gate.save(gate_path)

    cfg_base = load_config()
    cfg_opt = load_config()
    cfg_opt['rules']['cusum_enabled'] = True
    cfg_opt['calibration']['conformal_gate'] = str(gate_path)

    p_base, p_opt = AlertProcessor(cfg_base), AlertProcessor(cfg_opt)

    def _feat(t, d, aperture=0.30):
        return dict(
            schema_version=2, t=t, face_ok=1, hand_ok=1, mouth_visible=True,
            frame_valid=True, source_ok=True, detector_ok=True, classifier_ok=True,
            association_ambiguous=False, object_present=True, proximity_evidence=True,
            object_d_relative=d, candidate_object_d_relative=d, d_face_width=d,
            object_label='knife', object_conf=0.85, mouth_aperture=aperture,
        )

    # Fast intentional approach with opening mouth: CUSUM reaches DANGER in 0.25s (before fixed 0.40s dwell)
    obj_unsafe = dict(p_unsafe_raw=0.92, p_unsafe_cal=0.92, obj_class='knife', obj_conf=0.90, p_unknown_cal=0.02)
    base_danger_t = opt_danger_t = None
    for i, d in enumerate([0.45, 0.30, 0.20, 0.14, 0.10, 0.08, 0.08]):
        t = i * 0.08
        r0 = p_base.step(_feat(t, d), obj_unsafe)
        r1 = p_opt.step(_feat(t, d), obj_unsafe)
        if r0['level'] == 2 and base_danger_t is None:
            base_danger_t = t
        if r1['level'] == 2 and opt_danger_t is None:
            opt_danger_t = t
    assert opt_danger_t is not None and (base_danger_t is None or opt_danger_t < base_danger_t)

    # Conformal gate downgrades borderline p_unsafe=0.22 (which fixed 0.70 threshold calls 'safe') to 'uncertain'
    p_opt.reset()
    obj_borderline = dict(p_unsafe_raw=0.22, p_unsafe_cal=0.22, obj_class='toy', obj_conf=0.78, p_unknown_cal=0.05)
    r_conf = p_opt.step(_feat(5.0, 0.80, aperture=0.05), obj_borderline)
    assert r_conf['obj_status'] == 'uncertain' and r_conf['conformal_decision'] == 'uncertain'


def test_calibrate_conformal_everyday_object_vs_image_comparison():
    import importlib.util
    from pathlib import Path
    import pandas as pd
    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location('cal_conf', root / 'scripts/calibrate_conformal_everyday.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    rng = np.random.default_rng(7)
    rows = []
    for obj in range(80):
        unsafe = obj < 40
        base = rng.uniform(0.60, 0.96) if unsafe else rng.uniform(0.02, 0.35)
        for v in range(4):
            p = float(np.clip(base - (0.18 if unsafe and v == 0 else 0.0) + rng.normal(0, 0.03), 0.001, 0.999))
            rows.append(dict(source='everyday', part='dev', obj_id=f'o{obj}', category='knife' if unsafe else 'cup',
                             y_unsafe=unsafe, p_unsafe=p))
    df = pd.DataFrame(rows)
    pac_gate, summ = mod.fit_and_compare(df, {'dev': df}, alpha=0.05, delta=0.05)
    assert pac_gate.safe_pass_max <= summ['gates']['image_conformal']['safe_pass_max']
    ev = summ['evaluations']['dev']
    assert ev['object_pac_conformal_a0.05_d0.05']['unsafe_miss_rate_object'] <= ev['image_conformal_a0.05']['unsafe_miss_rate_object']

