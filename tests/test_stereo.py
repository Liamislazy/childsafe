import math

import cv2
import numpy as np
import pytest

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
