"""Two-camera (stereo) geometry: calibration, triangulation and metric mouth-object distance.

One camera sees only a 2-D image: an object held in front of the face, 30 cm from the mouth,
can overlap the mouth in the picture exactly like an object at the mouth. A second camera from
another angle fixes the depth. With both cameras calibrated against a printed checkerboard
(known square size), a point seen in both images can be triangulated to a 3-D position, and the
mouth-object distance comes out in millimetres instead of face widths.

Pieces, in the order they are used:
  1. checkerboard corners from many image pairs  -> calibrate()           (scripts/calibrate_stereo.py)
  2. the saved StereoCalibration                  -> StereoCalibration.load()
  3. mouth centre + object tip in each view       -> mouth_object_distance()

Every result carries the reprojection error: the triangulated 3-D point is projected back into
each image and compared with the measured pixel. A large error means the two pixels were not the
same physical point (wrong match, wrong person, cameras moved since calibration), so the distance
must not be trusted. Nothing here decides an alert; it only measures.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path

import cv2
import numpy as np


@dataclass
class StereoCalibration:
    K1: np.ndarray            # 3x3 camera matrix, camera 1 (reference frame: camera 1)
    D1: np.ndarray            # distortion coefficients, camera 1
    K2: np.ndarray
    D2: np.ndarray
    R: np.ndarray             # rotation from camera 1 to camera 2
    T: np.ndarray             # translation from camera 1 to camera 2, in square_mm units (mm)
    size1: tuple              # (width, height) of camera 1 images used for calibration
    size2: tuple
    rms: float = math.nan     # stereo calibration RMS reprojection error, pixels
    square_mm: float = math.nan

    @property
    def baseline_mm(self) -> float:
        return float(np.linalg.norm(self.T))

    def projections(self):
        """Projection matrices for undistorted, normalised image points (identity intrinsics)."""
        P1 = np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = np.hstack([self.R, self.T.reshape(3, 1)])
        return P1, P2

    def to_json(self) -> dict:
        arr = lambda a: np.asarray(a, float).tolist()
        return dict(K1=arr(self.K1), D1=arr(self.D1), K2=arr(self.K2), D2=arr(self.D2), R=arr(self.R),
                    T=arr(self.T), size1=list(self.size1), size2=list(self.size2), rms=self.rms,
                    square_mm=self.square_mm, baseline_mm=self.baseline_mm)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=2), encoding='utf-8')

    @classmethod
    def load(cls, path) -> 'StereoCalibration':
        d = json.loads(Path(path).read_text(encoding='utf-8'))
        a = lambda k: np.asarray(d[k], float)
        return cls(a('K1'), a('D1'), a('K2'), a('D2'), a('R'), a('T').reshape(3), tuple(d['size1']),
                   tuple(d['size2']), d.get('rms', math.nan), d.get('square_mm', math.nan))


def board_points(pattern, square_mm):
    """3-D corner positions of a checkerboard with `pattern` = (inner corners across, down)."""
    cols, rows = pattern
    grid = np.zeros((rows * cols, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_mm
    return grid


def find_corners(gray, pattern):
    """Sub-pixel checkerboard corners, or None when the whole board is not found."""
    found, corners = cv2.findChessboardCorners(
        gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)


def calibrate(corners1, corners2, pattern, square_mm, size1, size2) -> StereoCalibration:
    """Calibrate each camera on its own, then the pair with those intrinsics fixed.

    corners1[i] and corners2[i] must come from the same moment (same board pose) in both cameras.
    """
    if len(corners1) != len(corners2) or len(corners1) < 3:
        raise ValueError('need at least 3 board poses seen by both cameras')
    obj = [board_points(pattern, square_mm)] * len(corners1)
    _, K1, D1, _, _ = cv2.calibrateCamera(obj, corners1, tuple(size1), None, None)
    _, K2, D2, _, _ = cv2.calibrateCamera(obj, corners2, tuple(size2), None, None)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(
        obj, corners1, corners2, K1, D1, K2, D2, tuple(size1), criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC)
    return StereoCalibration(K1, D1, K2, D2, R, T.reshape(3), tuple(size1), tuple(size2), float(rms), float(square_mm))


def _normalise(K, D, pt):
    return cv2.undistortPoints(np.asarray(pt, np.float64).reshape(1, 1, 2), K, D).reshape(2)


def _project(K, D, R, T, X):
    rvec, _ = cv2.Rodrigues(np.asarray(R, np.float64))
    img, _ = cv2.projectPoints(np.asarray(X, np.float64).reshape(1, 1, 3), rvec,
                               np.asarray(T, np.float64).reshape(3, 1), K, D)
    return img.reshape(2)


def triangulate(cal: StereoCalibration, pt1, pt2):
    """3-D point (mm, camera-1 frame) from one pixel in each image, and the worst reprojection error (px)."""
    if not all(math.isfinite(v) for v in (*pt1, *pt2)):
        return None, math.nan
    n1, n2 = _normalise(cal.K1, cal.D1, pt1), _normalise(cal.K2, cal.D2, pt2)
    P1, P2 = cal.projections()
    Xh = cv2.triangulatePoints(P1, P2, n1.reshape(2, 1), n2.reshape(2, 1)).reshape(4)
    if abs(Xh[3]) < 1e-12:
        return None, math.nan
    X = Xh[:3] / Xh[3]
    if X[2] <= 0 or (cal.R @ X + cal.T)[2] <= 0:   # behind either camera: not a real match
        return None, math.nan
    e1 = np.linalg.norm(_project(cal.K1, cal.D1, np.eye(3), np.zeros(3), X) - np.asarray(pt1, float))
    e2 = np.linalg.norm(_project(cal.K2, cal.D2, cal.R, cal.T, X) - np.asarray(pt2, float))
    return X, float(max(e1, e2))


def mouth_object_distance(cal: StereoCalibration, mouth1, mouth2, tip1, tip2, max_reproj_px=8.0) -> dict:
    """Metric distance between the mouth centre and the object's end nearest the mouth.

    `ok` is False when any point is missing, lies behind a camera, or reprojects worse than
    `max_reproj_px` (an untuned starting value): then d_mm must not be used.
    """
    M, em = triangulate(cal, mouth1, mouth2)
    O, eo = triangulate(cal, tip1, tip2)
    ok = M is not None and O is not None and em <= max_reproj_px and eo <= max_reproj_px
    d = float(np.linalg.norm(M - O)) if M is not None and O is not None else math.nan
    return dict(stereo_ok=bool(ok), stereo_d_mm=d if ok else math.nan, stereo_d_mm_raw=d,
                stereo_mouth_reproj_px=em, stereo_tip_reproj_px=eo,
                stereo_mouth_depth_mm=float(M[2]) if M is not None else math.nan,
                stereo_tip_depth_mm=float(O[2]) if O is not None else math.nan)
