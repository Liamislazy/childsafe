import math

import cv2
import numpy as np
import pytest

from childsafe.evaluation import stereo_sim as sim
from childsafe.vision import stereo
from childsafe.vision.elevated import mask_tip
from childsafe.vision.stereo import (StereoCalibration, board_points, calibrate, mouth_object_distance,
                                     triangulate)

SIZE = (1280, 720)
K = np.array([[900., 0, 640], [0, 900., 360], [0, 0, 1]])
D = np.zeros(5)
# Camera 2 sits 400 mm to the right of camera 1 and turns 25 degrees back towards the scene.
R2, _ = cv2.Rodrigues(np.array([0., math.radians(25), 0.]))
T2 = -R2 @ np.array([400., 0., 0.])


def project(X, R=np.eye(3), T=np.zeros(3)):
    rvec, _ = cv2.Rodrigues(R)
    img, _ = cv2.projectPoints(np.asarray(X, float).reshape(-1, 1, 3), rvec, T.reshape(3, 1), K, D)
    return img.reshape(-1, 2)


def true_calibration():
    return StereoCalibration(K, D, K, D, R2, T2, SIZE, SIZE, 0., 25.)


def test_triangulation_recovers_a_known_point():
    X = np.array([120., -40., 900.])
    p1, p2 = project(X)[0], project(X, R2, T2)[0]
    Y, err = triangulate(true_calibration(), p1, p2)
    assert np.allclose(Y, X, atol=1e-3) and err < 1e-3


def test_object_in_front_of_the_face_is_not_at_the_mouth():
    """The case one camera cannot solve: same pixel in camera 1, 300 mm apart in depth."""
    mouth = np.array([0., 0., 900.])
    tip = mouth * (600. / 900.)               # on camera 1's ray through the mouth, 300 mm closer
    m1, t1 = project(mouth)[0], project(tip)[0]
    assert np.allclose(m1, t1, atol=1e-6)    # camera 1 alone: the object covers the mouth
    m2, t2 = project(mouth, R2, T2)[0], project(tip, R2, T2)[0]
    r = mouth_object_distance(true_calibration(), m1, m2, t1, t2)
    assert r['stereo_ok'] and r['stereo_d_mm'] == pytest.approx(300., abs=0.5)
    at_mouth = mouth + np.array([0., 15., 0.])  # really at the lips: 15 mm below the mouth centre
    r = mouth_object_distance(true_calibration(), m1, m2, project(at_mouth)[0], project(at_mouth, R2, T2)[0])
    assert r['stereo_d_mm'] == pytest.approx(15., abs=0.5)


def test_mismatched_points_are_rejected_by_reprojection():
    X = np.array([0., 0., 900.])
    p1 = project(X)[0]
    wrong = project(np.array([0., 150., 900.]), R2, T2)[0]   # a different point in camera 2
    r = mouth_object_distance(true_calibration(), p1, wrong, p1, wrong)
    assert not r['stereo_ok'] and math.isnan(r['stereo_d_mm'])
    r = mouth_object_distance(true_calibration(), p1, (math.nan, math.nan), p1, p1)
    assert not r['stereo_ok']


def test_calibration_from_board_views_recovers_the_rig(tmp_path):
    rng = np.random.default_rng(0)
    pattern, square = (9, 6), 25.
    grid = board_points(pattern, square) - np.array([4 * square, 2.5 * square, 0])
    c1, c2 = [], []
    for _ in range(5000):
        if len(c1) == 15:
            break
        R, _ = cv2.Rodrigues(rng.uniform(-.4, .4, 3))
        T = np.array([rng.uniform(-150, 150), rng.uniform(-80, 80), rng.uniform(700, 1100)])
        X = grid @ R.T + T
        a, b = project(X), project(X, R2, T2)
        if (a.min() < 0 or b.min() < 0 or (a > SIZE).any() or (b > SIZE).any()):
            continue
        noise = lambda p: (p + rng.normal(0, .1, p.shape)).astype(np.float32).reshape(-1, 1, 2)
        c1.append(noise(a)); c2.append(noise(b))
    assert len(c1) == 15, "simulated camera 2 does not see the board"
    cal = calibrate(c1, c2, pattern, square, SIZE, SIZE)
    assert cal.rms < .5
    assert cal.baseline_mm == pytest.approx(400., rel=.02)
    path = tmp_path / 'stereo.json'
    cal.save(path)
    loaded = StereoCalibration.load(path)
    assert loaded.baseline_mm == pytest.approx(cal.baseline_mm)
    with pytest.raises(ValueError):
        calibrate(c1[:2], c2[:2], pattern, square, SIZE, SIZE)


def test_mask_tip_is_the_mask_pixel_nearest_the_mouth():
    mask = np.zeros((100, 100), bool)
    mask[60:90, 48:52] = True                 # a pen pointing up towards a mouth at (50, 40)
    assert mask_tip(mask, (50., 40.)) == (48., 60.) or mask_tip(mask, (50., 40.))[1] == 60.
    assert all(math.isnan(v) for v in mask_tip(None, (50., 40.)))
    assert all(math.isnan(v) for v in mask_tip(mask, (math.nan, 40.)))


# --- lower bound from two outlines, and the rule-out decision (simulated solid rods) ---

MOUTH = np.array([0., 0., 900.])


def seen(cal, a, b, radius=5.):
    return [sim.rod_mask(cal, np.asarray(a, float), np.asarray(b, float), radius, cam) for cam in (1, 2)]


def mouths(cal):
    return sim.view(cal, MOUTH, 1)[0], sim.view(cal, MOUTH, 2)[0]


def test_lens_model_matches_opencv():
    cal = sim.rig(40)
    cal.D1 = np.array([.08, -.12, .002, -.001, .05])
    X = np.random.default_rng(0).uniform([-300, -150, 700], [300, 150, 1200], (50, 3))
    mask = np.zeros((720, 1280), bool)
    for u, v in np.rint(sim.view(cal, X, 1)).astype(int):
        mask[v, u] = True
    away = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    view = (away, cal.size1, cal.K1, cal.D1, np.eye(3), np.zeros(3), 0.)
    assert stereo._possible(X, view, 1.).all()


@pytest.mark.parametrize('angle', [25, 40, 60])
def test_hull_never_reads_farther_than_the_object(angle):
    rng, cal = np.random.default_rng(angle), sim.rig(angle)
    for gap in (0, 30, 120):
        for _ in range(4):
            a, b, r = sim.random_rod(rng, MOUTH, gap)
            masks = seen(cal, a, b, r)
            if all(m.any() for m in masks):
                assert stereo.hull_distance(cal, MOUTH, *masks) <= sim.rod_distance(MOUTH, a, b, r) + 1e-6


def test_overlap_in_camera_1_is_ruled_out_only_when_really_far():
    cal = sim.rig(40)
    m1, m2 = mouths(cal)
    front = seen(cal, [0, 0, 600], [0, 120, 600])           # 300 mm in front, covers the mouth in camera 1
    assert front[0][int(m1[1]), int(m1[0])]
    assert stereo.rule_out_near(cal, m1, m2, *front, near_mm=40, gap_s=0)['verdict'] == 'far'
    at = seen(cal, [0, 8, 890], [0, 120, 850])
    assert stereo.rule_out_near(cal, m1, m2, *at, near_mm=40, gap_s=0)['verdict'] == 'possible'


def test_motion_between_frames_does_not_rule_out_an_object_at_the_mouth():
    cal = sim.rig(40)
    m1, m2 = mouths(cal)
    k1 = seen(cal, [0, 8, 890], [0, 120, 850])[0]
    k2 = seen(cal, [60, 8, 890], [60, 120, 850])[1]         # 60 mm sideways by the time camera 2 fired
    true = sim.rod_distance(MOUTH, [0, 8, 890], [0, 120, 850], 5.)
    assert stereo.hull_distance(cal, MOUTH, k1, k2) > true + 10        # reads too far when motion is ignored
    assert stereo.hull_distance(cal, MOUTH, k1, k2, motion_mm=60) <= true
    r = stereo.rule_out_near(cal, m1, m2, k1, k2, near_mm=40, gap_s=.04, max_speed_mm_s=1500)
    assert r['verdict'] != 'far'
    assert stereo.rule_out_near(cal, m1, m2, k1, k2, near_mm=40, gap_s=.2)['reason'] == 'frames too far apart in time'


def test_missing_or_mismatched_evidence_is_unknown_not_far():
    cal = sim.rig(40)
    m1, m2 = mouths(cal)
    k1, k2 = seen(cal, [0, 8, 890], [0, 120, 850])
    ask = lambda *a, **k: stereo.rule_out_near(cal, *a, near_mm=40, gap_s=0, **k)['verdict']
    other = seen(cal, [-250, 60, 1000], [-180, 150, 1000])[1]
    top_hidden = seen(cal, [0, 60, 871], [0, 120, 850])[1]
    nowhere = np.zeros_like(k1)
    assert ask(m1, m2, k1, other) == 'unknown'
    assert ask(m1, m2, k1, top_hidden) == 'unknown'
    assert ask(m1, m2, k1, nowhere) == ask(m1, m2, None, k2) == 'unknown'
    assert ask(m1, (math.nan, math.nan), k1, k2) == ask(m1, m2 + [0, 60], k1, k2) == 'unknown'
    assert ask(m1, m2, k1, k2, score_ok=False) == ask(m1, m2, k1, k2, same_name=False) == 'unknown'


def test_hand_over_the_mouth_keeps_the_object_possible():
    cal = sim.rig(40)
    front = seen(cal, [0, 0, 600], [0, 120, 600])
    hands = [stereo.hand_region([np.column_stack([m + [dx, dy] for dx, dy in
             ((-40, -40), (40, -40), (40, 40), (-40, 40))]).T], (1280, 720)) for m in mouths(cal)]
    assert stereo.hull_distance(cal, MOUTH, *front) > 100
    assert stereo.hull_distance(cal, MOUTH, *front, hidden1=hands[0], hidden2=hands[1]) == 0


def test_hull_rejects_a_mask_of_the_wrong_size():
    with pytest.raises(ValueError):
        stereo.hull_distance(sim.rig(40), MOUTH, np.ones((360, 640), bool), np.ones((720, 1280), bool))


# --- camera 2 has lost the mouth: camera 1's direction + the last 3-D position ---

def turned_head(cal, yaw):
    """Head as a ball with the mouth on its surface, turned `yaw` degrees away from camera 2."""
    f = np.array([-math.sin(math.radians(yaw)), 0, -math.cos(math.radians(yaw))])
    assert (-cal.R.T @ cal.T - MOUTH) @ f < 0            # camera 2 really cannot see the mouth
    return f, (MOUTH - f * 95, 95.)


def from_anchor(cal, k1, k2, **kw):
    kw = {**dict(near_mm=40, gap_s=0., age_s=.2, anchor_xyz=MOUTH + [10, 0, 20]), **kw}
    return stereo.rule_out_from_anchor(cal, kw.pop('mouth1', sim.view(cal, MOUTH, 1)[0]), kw.pop('anchor_xyz'),
                                       kw.pop('age_s'), k1, k2, **kw)


def test_lost_mouth_never_rules_out_an_object_at_the_mouth_behind_the_head():
    cal, rng = sim.rig(60), np.random.default_rng(2)
    f, head = turned_head(cal, 45)
    seen_any = 0
    for _ in range(30):
        a, b, r = sim.random_rod(rng, MOUTH, rng.uniform(0, 20), facing=f)
        ks = [sim.rod_mask(cal, a, b, r, cam, head) for cam in (1, 2)]
        if all(k.any() for k in ks):
            seen_any += 1
            assert from_anchor(cal, *ks)['verdict'] != 'far'
    assert seen_any > 10


def test_object_along_the_line_between_the_cameras_is_not_ruled_out_at_the_mouth():
    cal = sim.rig(60)
    f, head = turned_head(cal, 45)
    base = -cal.R.T @ cal.T / np.linalg.norm(cal.T)       # rod parallel to the line between the cameras
    for sign in (1, -1):
        a = MOUTH + f * 12
        ks = [sim.rod_mask(cal, a, a + sign * base * 160, 5., cam, head) for cam in (1, 2)]
        if all(k.any() for k in ks):
            assert from_anchor(cal, *ks)['verdict'] != 'far'


def test_lost_mouth_still_rules_out_a_far_overlap_and_explains_every_refusal():
    cal = sim.rig(60)
    _, head = turned_head(cal, 45)
    k1, k2 = [sim.rod_mask(cal, np.array([0, 0, 560.]), np.array([0, 120, 560.]), 5., cam, head) for cam in (1, 2)]
    assert from_anchor(cal, k1, k2)['verdict'] == 'far'
    why = lambda **kw: from_anchor(cal, k1, k2, **kw)['reason']
    assert why(age_s=.8) == 'last 3-D mouth position too old'
    assert why(anchor_xyz=None) == 'no earlier 3-D mouth position'
    assert why(gap_s=.2) == 'frames too far apart in time'
    assert why(anchor_xyz=MOUTH + [150, 0, 0]) == 'mouth moved too far since the last 3-D position'
    assert why(mouth1=(math.nan, math.nan)) == 'mouth not seen by camera 1'
    assert why(score_ok=False) and why(same_name=False)
    assert from_anchor(cal, k1, np.zeros_like(k2))['reason'] == 'object not seen by both cameras'


def test_mouth_check_keeps_the_anchor_only_for_the_same_person_and_time():
    cal = sim.rig(60)
    m1, m2 = mouths(cal)
    far = seen(cal, [0, 0, 560], [0, 120, 560])
    lost = (math.nan, math.nan)
    c = stereo.MouthCheck(cal, 40, max_age_s=.5)
    assert c.update(0., 'p1', m1, lost, *far, 0.)['anchor']['reason'] == 'no earlier 3-D mouth position'
    first = c.update(.1, 'p1', m1, m2, *far, 0.)
    assert first['mode'] == 'both' and first['both']['verdict'] == first['anchor']['verdict'] == 'far'
    r = c.update(.3, 'p1', m1, lost, *far, 0.)
    assert r['mode'] == 'anchor' and r['both']['verdict'] == 'unknown' and r['anchor']['verdict'] == 'far'
    assert c.update(.7, 'p1', m1, lost, *far, 0.)['anchor']['reason'] == 'last 3-D mouth position too old'
    c.update(.8, 'p1', m1, m2, *far, .2)                  # late pair: must not refresh the anchor
    assert c.update(.81, 'p1', m1, lost, *far, 0.)['anchor']['reason'] == 'last 3-D mouth position too old'
    c.update(.9, 'p1', m1, m2, *far, 0.)
    assert c.update(1., 'p2', m1, lost, *far, 0.)['anchor']['reason'] == 'no earlier 3-D mouth position'
    disagree = c.update(1.1, 'p2', m1, m2 + [0, 60], *far, 0.)
    assert disagree['mode'] == 'both' and disagree['anchor']['verdict'] == 'unknown'


def test_board_check_measures_scale_and_projection_errors():
    cal = sim.rig(30)
    board = stereo.board_points((9, 6), 25.) + [-100, -60, 900]
    c1, c2 = sim.view(cal, board, 1), sim.view(cal, board, 2)
    good = stereo.board_check(cal, c1, c2, (9, 6))
    assert good['board_error_mm'] < .01 and good['reproj_px'] < .01 and good['depth_mm'] == pytest.approx(900, abs=.1)
    wrong = sim.rig(30)
    wrong.T = wrong.T * 1.05                              # calibrated with the wrong square size
    assert stereo.board_check(wrong, c1, c2, (9, 6))['board_error_mm'] > 5
