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
    pts = corners.reshape(pattern[1], pattern[0], 2)
    step = min(
        float(np.median(np.linalg.norm(pts[:, 1:] - pts[:, :-1], axis=-1))),
        float(np.median(np.linalg.norm(pts[1:, :] - pts[:-1, :], axis=-1))),
    )
    # Keep cornerSubPix window strictly smaller than half a square so distant small boards never snap to neighbors.
    win = max(2, min(11, int(step * 0.35)))
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 1e-3)
    return cv2.cornerSubPix(gray, corners, (win, win), (-1, -1), criteria)


def align_corners(corners1, corners2):
    """Canonicalise checkerboard corner order (top-left -> bottom-right) across both views."""
    c1 = np.asarray(corners1, np.float32)
    c2 = np.asarray(corners2, np.float32)
    v1 = c1.reshape(-1, 2)[-1] - c1.reshape(-1, 2)[0]
    if float(v1[0] + v1[1]) < 0.0:
        c1 = c1[::-1].copy()
        v1 = -v1
    v2 = c2.reshape(-1, 2)[-1] - c2.reshape(-1, 2)[0]
    if float(np.dot(v1, v2)) < 0.0:
        c2 = c2[::-1].copy()
    return c1, c2


def _initial_camera_matrix(size):
    w, h = float(size[0]), float(size[1])
    return np.array([[w, 0.0, w / 2.0], [0.0, w, h / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def calibrate(corners1, corners2, pattern, square_mm, size1, size2) -> StereoCalibration:
    """Calibrate each camera on its own, then the pair with those intrinsics fixed.

    corners1[i] and corners2[i] must come from the same moment (same board pose) in both cameras.
    """
    if len(corners1) != len(corners2) or len(corners1) < 3:
        raise ValueError('need at least 3 board poses seen by both cameras')
    aligned = [align_corners(a, b) for a, b in zip(corners1, corners2)]
    c1 = [a for a, _ in aligned]
    c2 = [b for _, b in aligned]
    obj = [board_points(pattern, square_mm)] * len(c1)
    # Well-conditioned pinhole model for webcams: centered optical axis, square pixels, radial k1/k2 only.
    mono_flags = (
        cv2.CALIB_USE_INTRINSIC_GUESS
        | cv2.CALIB_FIX_PRINCIPAL_POINT
        | cv2.CALIB_FIX_ASPECT_RATIO
        | cv2.CALIB_ZERO_TANGENT_DIST
        | cv2.CALIB_FIX_K3
    )
    _, K1, D1, _, _ = cv2.calibrateCamera(obj, c1, tuple(size1), _initial_camera_matrix(size1), None, flags=mono_flags)
    _, K2, D2, _, _ = cv2.calibrateCamera(obj, c2, tuple(size2), _initial_camera_matrix(size2), None, flags=mono_flags)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms, K1, D1, K2, D2, R, T, _, _ = cv2.stereoCalibrate(
        obj, c1, c2, K1, D1, K2, D2, tuple(size1), criteria=criteria, flags=cv2.CALIB_FIX_INTRINSIC)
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


def _ball(max_mm, step_mm, _cache={}):
    """Grid offsets inside a ball, sorted by radius (cached: the same ball is used every frame)."""
    key = (float(max_mm), float(step_mm))
    if key not in _cache:
        n = int(math.ceil(max_mm / step_mm))
        g = np.arange(-n, n + 1) * float(step_mm)
        off = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3)
        radius = np.linalg.norm(off, axis=1)
        order = np.argsort(radius, kind='stable')
        order = order[radius[order] <= max_mm]
        _cache.clear()
        _cache[key] = (off[order], radius[order])
    return _cache[key]


def hull_distance(cal: StereoCalibration, mouth_xyz, mask1, mask2, max_mm=200., step_mm=10., margin_px=2.,
                  hidden1=None, hidden2=None, motion_mm=0.) -> float:
    """Lower bound (mm) on the distance from the mouth to an object seen as a mask in both views.

    The object must lie where both masks allow it (its visual hull, Laurentini 1994, doi
    10.1109/34.273735). The nearest such place to the mouth is therefore never farther than the
    object itself. No point matching is needed, so it cannot mix up two different ends of an
    object, which mouth_object_distance() can. Use a LARGE value as evidence that the object is
    not at the mouth; a small value only means "cannot rule it out".

    Everything uncertain is counted as possible object, which can only lower the result:
    `margin_px` widens both masks, the grid spacing is subtracted, places outside an image
    cannot be excluded by it, and `hidden1`/`hidden2` (boolean images) mark pixels where the
    object could be covered, such as the hand holding it. `motion_mm` is how far the object may
    have moved between the two frames: camera 2's mask is widened by that much, so the result
    holds for the object as it was in camera 1's frame.
    Not covered: a segmentation mask that misses part of a visible object, or a wrong mouth
    position. rule_out_near() leaves room for the second.
    Returns inf when nothing within `max_mm` is possible, nan when an input is missing.
    """
    if mouth_xyz is None or mask1 is None or mask2 is None or not np.any(mask1) or not np.any(mask2):
        return math.nan
    M = np.asarray(mouth_xyz, float).reshape(3)
    if not np.isfinite(M).all():
        return math.nan
    half = step_mm * math.sqrt(3) / 2             # farthest any place is from its grid point
    return _nearest(M, _views(cal, mask1, mask2, hidden1, hidden2, half, motion_mm), max_mm, step_mm, margin_px)


def _views(cal, mask1, mask2, hidden1, hidden2, half, motion_mm):
    """Per camera: distance of every pixel to where the object may be, plus what is needed to project."""
    views = []
    for mask, hidden, size, K, D, R, T, move in (
            (mask1, hidden1, cal.size1, cal.K1, cal.D1, np.eye(3), np.zeros(3), 0.),
            (mask2, hidden2, cal.size2, cal.K2, cal.D2, cal.R, cal.T, max(0., float(motion_mm)))):
        if mask.shape != (size[1], size[0]):
            raise ValueError(f'mask is {mask.shape[::-1]}, calibration is {tuple(size)}')
        possible = np.asarray(mask, bool) if hidden is None else np.asarray(mask, bool) | np.asarray(hidden, bool)
        away = cv2.distanceTransform((~possible).astype(np.uint8), cv2.DIST_L2, 5)
        views.append((away, size, K, np.ravel(D), np.asarray(R, float), np.asarray(T, float).reshape(3), half + move))
    return views


def _nearest(M, views, max_mm, step_mm, margin_px):
    off, radius = _ball(max_mm, step_mm)
    half = step_mm * math.sqrt(3) / 2
    # Nearest places first, so the search ends as soon as one place is possible in both views.
    start = 0
    while start < len(off):
        stop = min(len(off), max(2000, start * 2))
        keep = np.arange(start, stop)
        for view in views:
            keep = keep[_possible(M + off[keep], view, margin_px)]
            if not len(keep):
                break
        if len(keep):
            return max(0., float(radius[keep[0]]) - half)
        start = stop
    return math.inf


def _possible(X, view, margin_px):
    """Which places X (mm, camera-1 frame) this view cannot exclude, allowing the view's `room` mm around each."""
    away, size, K, D, R, T, room = view
    P = X @ R.T + T
    z = P[:, 2]
    ok = z <= room                                 # beside or behind the camera: cannot be excluded
    front = np.flatnonzero(~ok)
    # Same lens model as cv2.projectPoints, which is too slow here (it always builds a Jacobian).
    k = np.zeros(8); k[:min(8, len(D))] = D[:8]
    x, y = P[front, 0] / z[front], P[front, 1] / z[front]
    r2 = x * x + y * y
    radial = (1 + r2 * (k[0] + r2 * (k[1] + r2 * k[4]))) / (1 + r2 * (k[5] + r2 * (k[6] + r2 * k[7])))
    xd = x * radial + 2 * k[2] * x * y + k[3] * (r2 + 2 * x * x)
    yd = y * radial + k[2] * (r2 + 2 * y * y) + 2 * k[3] * x * y
    u, v = K[0, 0] * xd + K[0, 2], K[1, 1] * yd + K[1, 2]
    reach = max(K[0, 0], K[1, 1]) * room / np.maximum(z[front] - room, 1.) * 1.2 + margin_px
    inside = (u >= 0) & (u <= size[0] - 1) & (v >= 0) & (v <= size[1] - 1)
    hit = ~inside
    hit[inside] = away[np.rint(v[inside]).astype(int), np.rint(u[inside]).astype(int)] <= reach[inside]
    ok[front] = hit
    return ok


def outline_gap_mm(cal: StereoCalibration, mask1, mask2, depth_mm) -> float:
    """How badly the two outlines fail to be one object (mm at `depth_mm`); near 0 when they match.

    Planes through both camera centres cut an object from one edge to the other. For one whole
    object that range of planes is the same in both views (epipolar tangency). It differs when the
    views picked different objects, or when one end is hidden or missing from a mask. An end
    hidden ALONG such a plane (parallel to the line between the cameras) does not show up here.
    """
    base = -np.asarray(cal.R).T @ np.asarray(cal.T, float).reshape(3)      # camera 2 centre, camera-1 frame
    base = base / np.linalg.norm(base)
    up = np.cross(base, [0., 0., 1.]) if abs(base[2]) < .9 else np.cross(base, [0., 1., 0.])
    up /= np.linalg.norm(up)
    ahead = np.cross(up, base)
    ends = []
    for mask, K, D, R in ((mask1, cal.K1, cal.D1, np.eye(3)), (mask2, cal.K2, cal.D2, np.asarray(cal.R))):
        contours, _ = cv2.findContours(np.asarray(mask, np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contours:
            return math.nan
        px = np.concatenate(contours).reshape(-1, 1, 2).astype(np.float64)
        ray = np.column_stack([cv2.undistortPoints(px, K, D).reshape(-1, 2), np.ones(len(px))]) @ R
        angle = np.arctan2(ray @ up, ray @ ahead)
        angle = (angle + math.pi / 2) % math.pi - math.pi / 2              # a plane, not a half-plane
        ends.append((angle.min(), angle.max()))
    return float(depth_mm * max(abs(ends[0][0] - ends[1][0]), abs(ends[0][1] - ends[1][1])))


def essential_matrix(cal: StereoCalibration) -> np.ndarray:
    """Calibrated essential matrix E = [T]_x R relating undistorted rays from cam 1 to cam 2."""
    tx, ty, tz = np.asarray(cal.T, float).reshape(3)
    skew = np.array([[0., -tz, ty], [tz, 0., -tx], [-ty, tx, 0.]], dtype=float)
    return skew @ np.asarray(cal.R, float)


def _sample_mask_pixels(mask, max_points: int = 96) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return np.empty((0, 2), dtype=np.float64)
    if len(xs) > max_points:
        idx = np.linspace(0, len(xs) - 1, max_points, dtype=int)
        xs, ys = xs[idx], ys[idx]
    return np.column_stack([xs.astype(np.float64), ys.astype(np.float64)])


def has_3d_support(cal: StereoCalibration, mask1, mask2, *, min_depth_mm: float = 120.,
                   max_depth_mm: float = 5000., max_reproj_px: float = 12., max_samples: int = 80) -> dict:
    """Verify that mask1 and mask2 share at least one physically valid 3-D point in front of both cameras.

    Fixes the empty-hull loophole: if two cameras detected two DIFFERENT physical objects whose rays
    never intersect in front of both cameras, hull_distance() around the mouth finds no intersection
    and returns inf -> false 'far'. Requiring verified 3-D support blocks mismatched-object false vetoes.
    """
    pts1 = _sample_mask_pixels(mask1, max_samples)
    pts2 = _sample_mask_pixels(mask2, max_samples)
    if not len(pts1) or not len(pts2):
        return dict(supported=False, best_reproj_px=math.nan, depth_mm=math.nan)
    n1 = cv2.undistortPoints(pts1.reshape(-1, 1, 2), cal.K1, cal.D1).reshape(-1, 2)
    n2 = cv2.undistortPoints(pts2.reshape(-1, 1, 2), cal.K2, cal.D2).reshape(-1, 2)
    h1 = np.column_stack([n1, np.ones(len(n1))])
    h2 = np.column_stack([n2, np.ones(len(n2))])
    E = essential_matrix(cal)
    # Epipolar line in normalized cam-2 coordinates for each point in mask1: l2 = E x1
    l2 = h1 @ E.T                                                       # (N1, 3)
    denom = np.hypot(l2[:, 0], l2[:, 1]).clip(min=1e-12)[:, None]
    # Normalized perpendicular distance from each mask2 point to each cam-1 epipolar line
    dist_norm = np.abs(l2 @ h2.T) / denom                               # (N1, N2)
    focal = float(max(cal.K2[0, 0], cal.K2[1, 1]))
    dist_px = dist_norm * focal
    # Pick top candidate pairs with smallest epipolar error and verify positive-depth triangulation
    flat_order = np.argsort(dist_px.ravel())[:24]
    best_err, best_depth = math.inf, math.nan
    n2_len = len(pts2)
    for flat in flat_order:
        i, j = divmod(int(flat), n2_len)
        if dist_px[i, j] > max_reproj_px * 2.0 and math.isfinite(best_err):
            break
        X, err = triangulate(cal, pts1[i], pts2[j])
        if X is None or not math.isfinite(err):
            continue
        z1 = float(X[2])
        z2 = float((np.asarray(cal.R, float) @ X + np.asarray(cal.T, float).reshape(3))[2])
        if min_depth_mm <= z1 <= max_depth_mm and min_depth_mm <= z2 <= max_depth_mm:
            if err < best_err:
                best_err, best_depth = err, z1
                if best_err <= max_reproj_px:
                    return dict(supported=True, best_reproj_px=float(best_err), depth_mm=float(best_depth))
    return dict(supported=bool(best_err <= max_reproj_px),
                best_reproj_px=float(best_err) if math.isfinite(best_err) else math.nan,
                depth_mm=float(best_depth) if math.isfinite(best_depth) else math.nan)


def epipolar_axis_alignment(cal: StereoCalibration, mask2, ref_point_cam1=None) -> float:
    """|cos(theta)| in [0, 1] between mask2's principal axis and the local epipolar line in cam 2.

    Slender tips clipped along the epipolar direction (alignment -> 1) are invisible to outline_gap_mm().
    Returns 0.0 when the mask is roughly isotropic (aspect ratio < 1.8) or too small.
    """
    pts = _sample_mask_pixels(mask2, 256)
    if len(pts) < 6:
        return 0.0
    centered = pts - pts.mean(0, keepdims=True)
    cov = (centered.T @ centered) / max(1, len(pts) - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    if eigvals[1] <= 1e-6 or math.sqrt(eigvals[1] / max(eigvals[0], 1e-6)) < 1.8:
        return 0.0
    axis = eigvecs[:, 1]
    axis = axis / max(float(np.linalg.norm(axis)), 1e-12)
    # Epipolar direction in camera 2: line connecting epipole e2 = K2 * T to mask centroid
    c2 = pts.mean(0)
    T = np.asarray(cal.T, float).reshape(3)
    if ref_point_cam1 is not None and all(math.isfinite(v) for v in ref_point_cam1):
        n1 = _normalise(cal.K1, cal.D1, ref_point_cam1)
        l2 = essential_matrix(cal) @ np.array([n1[0], n1[1], 1.0])
        # Convert normalized line a*xn + b*yn + c = 0 direction (-b, a) to pixel direction
        epi_dir = np.array([-l2[1] * cal.K2[0, 0], l2[0] * cal.K2[1, 1]], dtype=float)
    elif abs(T[2]) > 1e-6:
        e2 = (cal.K2 @ T)[:2] / (cal.K2 @ T)[2]
        epi_dir = c2 - e2
    else:
        epi_dir = np.array([cal.K2[0, 0] * T[0], cal.K2[1, 1] * T[1]], dtype=float)
    norm = float(np.linalg.norm(epi_dir))
    if norm < 1e-9:
        return 0.0
    epi_dir /= norm
    return float(min(1.0, abs(float(np.dot(axis, epi_dir)))))


def _object_evidence_problem(mask1, mask2, score_ok, same_name, single_object_per_view):
    if not score_ok:
        return 'object mask not reliable'
    if not same_name:
        return 'cameras name different objects'
    if not single_object_per_view:
        return 'object association is ambiguous between cameras'
    for mask in (mask1, mask2):
        if mask is None or not np.any(mask):
            return 'object not seen by both cameras'
        if mask[[0, -1], :].any() or mask[:, [0, -1]].any():
            return 'object mask touches the image edge'
    return ''


def rule_out_near(cal: StereoCalibration, mouth1, mouth2, mask1, mask2, *, near_mm, gap_s, hidden1=None, hidden2=None,
                  max_speed_mm_s=1000., max_gap_s=.05, max_reproj_px=8., mouth_error_mm=15., max_outline_gap_mm=15.,
                  score_ok=True, same_name=True, single_object_per_view=True,
                  verify_3d_support=False, tip_uncertainty_mm=0.) -> dict:
    """Can the two views prove the object is farther than `near_mm` from the mouth?

    verdict 'far'      the object cannot be within near_mm: camera 1's "near" was an overlap
            'possible' it may be near, so the single-camera decision stands
            'unknown'  not enough evidence (`reason` says why), so that decision stands too
    Only 'far' may ever argue against an alert. The default allowances are UNTUNED starting values
    without a source: replace them with measured ones (hand speed and mouth error on dev trials).
    Callers using detector output must supply single_object_per_view, since class names and outlines
    alone cannot identify which detection in one view corresponds to the other.
    When `verify_3d_support=True`, requires a valid positive-depth 3-D intersection between mask1 and
    mask2 before allowing 'far' (blocking mismatched-object empty hulls). When `tip_uncertainty_mm > 0`,
    inflates the safety boundary proportionally to the mask's alignment with the epipolar direction
    to protect against epipolar-parallel slender tip truncation.
    """
    out = dict(verdict='unknown', reason='', hull_mm=math.nan, mouth_reproj_px=math.nan,
               outline_gap_mm=math.nan, gap_ms=float(gap_s) * 1000)
    if not math.isfinite(gap_s) or abs(gap_s) > max_gap_s:
        return {**out, 'reason': 'frames too far apart in time'}
    problem = _object_evidence_problem(mask1, mask2, score_ok, same_name, single_object_per_view)
    if problem:
        return {**out, 'reason': problem}
    M, err = triangulate(cal, mouth1, mouth2)
    out['mouth_reproj_px'] = err
    if M is None:
        return {**out, 'reason': 'mouth not seen by both cameras'}
    if err > max_reproj_px:
        return {**out, 'reason': 'mouth points disagree between cameras'}
    motion = abs(gap_s) * max_speed_mm_s
    out['outline_gap_mm'] = outline_gap_mm(cal, mask1, mask2, float(np.linalg.norm(M)))
    if not out['outline_gap_mm'] <= max_outline_gap_mm + motion:
        return {**out, 'reason': 'the two masks are not the same whole object'}
    if verify_3d_support:
        sup = has_3d_support(cal, mask1, mask2, max_reproj_px=max(max_reproj_px, 10.0))
        out['support_3d'] = sup['supported']
        out['support_reproj_px'] = sup['best_reproj_px']
        if not sup['supported']:
            return {**out, 'reason': 'the two masks have no valid 3-D intersection'}
    tip_pad = float(tip_uncertainty_mm) * epipolar_axis_alignment(cal, mask2, mouth1) if tip_uncertainty_mm > 0 else 0.0
    need = near_mm + mouth_error_mm + tip_pad
    d = hull_distance(cal, M, mask1, mask2, max_mm=max(200., need + 60.), hidden1=hidden1, hidden2=hidden2,
                      motion_mm=motion)
    return {**out, 'hull_mm': d, 'tip_pad_mm': round(tip_pad, 1), 'verdict': 'far' if d > need else 'possible'}


def hand_region(hands, size, grow=.35):
    """Pixels a hand may cover: the filled outline of each hand's 21 points, grown by `grow` hand sizes."""
    region = np.zeros((size[1], size[0]), np.uint8)
    for hand in hands or ():
        pts = np.asarray(hand, float)[:, :2]
        if not np.isfinite(pts).all():
            continue
        hull = cv2.convexHull(np.round(pts).astype(np.int32))
        cv2.fillConvexPoly(region, hull, 1)
        width = max(1, int(round(grow * float(np.ptp(pts, axis=0).max()))))
        cv2.polylines(region, [hull], True, 1, 2 * width)
    return region.astype(bool)


def rule_out_from_anchor(cal: StereoCalibration, mouth1, anchor_xyz, age_s, mask1, mask2, *, near_mm, gap_s,
                         hidden1=None, hidden2=None, max_speed_mm_s=1000., max_gap_s=.05, max_age_s=.5,
                         head_speed_mm_s=300., mouth_error_mm=15., depth_error_mm=20., max_outline_gap_mm=15.,
                         head_mm=100., score_ok=True, same_name=True, single_object_per_view=True) -> dict:
    """rule_out_near() for when camera 2 has lost the mouth but still sees the whole object.

    Camera 1 still gives the direction of the mouth; `anchor_xyz` is the last place both cameras
    agreed on, `age_s` seconds ago. The mouth can be anywhere on camera 1's ray within
    depth_error_mm + head_speed_mm_s * age_s of the anchor's depth; the object must be ruled out
    for all of it. Camera 2 usually loses the mouth because the head turned, and then the head can
    also cover the end of the object that is at the mouth, so an object whose mask comes within
    `head_mm` of the anchor in camera 2 gives 'unknown'. All defaults are UNTUNED.
    """
    out = dict(verdict='unknown', reason='', hull_mm=math.nan, mouth_reproj_px=math.nan,
               outline_gap_mm=math.nan, gap_ms=float(gap_s) * 1000)
    if not math.isfinite(gap_s) or abs(gap_s) > max_gap_s:
        return {**out, 'reason': 'frames too far apart in time'}
    problem = _object_evidence_problem(mask1, mask2, score_ok, same_name, single_object_per_view)
    if problem:
        return {**out, 'reason': problem}
    if anchor_xyz is None or not math.isfinite(age_s) or age_s < 0:
        return {**out, 'reason': 'no earlier 3-D mouth position'}
    if age_s > max_age_s:
        return {**out, 'reason': 'last 3-D mouth position too old'}
    if not np.isfinite(np.asarray(mouth1, float)).all():
        return {**out, 'reason': 'mouth not seen by camera 1'}
    M = np.asarray(anchor_xyz, float).reshape(3)
    ray = np.append(cv2.undistortPoints(np.asarray(mouth1, float).reshape(1, 1, 2), cal.K1, cal.D1).ravel(), 1.)
    moved = head_speed_mm_s * age_s
    if np.linalg.norm(ray * M[2] - M) > moved + mouth_error_mm:
        return {**out, 'reason': 'mouth moved too far since the last 3-D position'}
    motion = abs(gap_s) * max_speed_mm_s
    out['outline_gap_mm'] = outline_gap_mm(cal, mask1, mask2, float(np.linalg.norm(M)))
    if not out['outline_gap_mm'] <= max_outline_gap_mm + motion:
        return {**out, 'reason': 'the two masks are not the same whole object'}
    in2 = np.asarray(cal.R) @ M + np.asarray(cal.T, float).reshape(3)
    if in2[2] <= 0:
        return {**out, 'reason': 'mouth is not in front of camera 2'}
    centre = cv2.projectPoints(M.reshape(1, 3), cv2.Rodrigues(np.asarray(cal.R, float))[0],
                               np.asarray(cal.T, float).reshape(3, 1), cal.K2, cal.D2)[0].ravel()
    ys, xs = np.nonzero(mask2)
    if np.hypot(xs - centre[0], ys - centre[1]).min() <= (head_mm + moved) * cal.K2[0, 0] / in2[2]:
        return {**out, 'reason': 'head may cover part of the object in camera 2'}
    reach = depth_error_mm + moved
    depths = np.linspace(M[2] - reach, M[2] + reach, max(3, int(math.ceil(2 * reach / 20.)) + 1))
    need = near_mm + mouth_error_mm + float(np.linalg.norm(ray)) * (depths[1] - depths[0]) / 2
    step = 10.
    views = _views(cal, mask1, mask2, hidden1, hidden2, step * math.sqrt(3) / 2, motion)
    d = math.inf
    for z in depths:
        d = min(d, _nearest(ray * z, views, need + 2 * step, step, 2.))
        if d <= need:
            break
    return {**out, 'hull_mm': d, 'verdict': 'far' if d > need else 'possible'}


class MouthCheck:
    """Runs both versions of the check on the same frames and remembers the last 3-D mouth.

    'both'    only decides while both cameras see the mouth
    'anchor'  the same, and also tries rule_out_from_anchor() when only camera 1 sees it
    """
    def __init__(self, cal: StereoCalibration, near_mm, max_reproj_px=8., **anchor_limits):
        self.cal, self.near_mm, self.max_reproj_px, self.limits = cal, near_mm, max_reproj_px, anchor_limits
        self.anchor = None                              # (time, person, xyz)

    def update(self, t, person, mouth1, mouth2, mask1, mask2, gap_s, **evidence) -> dict:
        """`t` is camera 1's frame time; `person` identifies the tracks, so a new person drops the anchor."""
        if self.anchor is not None and (self.anchor[1] != person or t < self.anchor[0]):
            self.anchor = None
        both = rule_out_near(self.cal, mouth1, mouth2, mask1, mask2, near_mm=self.near_mm, gap_s=gap_s,
                             max_reproj_px=self.max_reproj_px, **evidence)
        seen2 = bool(np.isfinite(np.asarray(mouth2, float)).all())
        M, err = triangulate(self.cal, mouth1, mouth2)
        max_gap = self.limits.get('max_gap_s', .05)
        if M is not None and err <= self.max_reproj_px and math.isfinite(gap_s) and abs(gap_s) <= max_gap:
            self.anchor = (t, person, M)
        age = t - self.anchor[0] if self.anchor else math.nan
        if seen2:                                       # a mouth that disagrees is a warning, not a lost mouth
            return dict(both=both, anchor=both, mode='both', anchor_age_s=age)
        extra = rule_out_from_anchor(self.cal, mouth1, self.anchor[2] if self.anchor else None, age, mask1, mask2,
                                     near_mm=self.near_mm, gap_s=gap_s, **{**self.limits, **evidence})
        return dict(both=both, anchor=extra, mode='anchor', anchor_age_s=age)


def board_check(cal: StereoCalibration, corners1, corners2, pattern):
    """Errors of one checkerboard position NOT used for calibration; None if it cannot be placed.

    board_error_mm compares the outer corners' distances (sides and diagonals) with the real board.
    """
    corners1, corners2 = align_corners(corners1, corners2)
    pairs = [triangulate(cal, a, b) for a, b in zip(corners1.reshape(-1, 2), corners2.reshape(-1, 2))]
    if any(X is None for X, _ in pairs):
        return None
    X = np.array([X for X, _ in pairs])
    real = board_points(pattern, cal.square_mm)
    cols = pattern[0]
    outer = [0, cols - 1, len(X) - cols, len(X) - 1]
    error = max(abs(np.linalg.norm(X[i] - X[j]) - np.linalg.norm(real[i] - real[j]))
                for k, i in enumerate(outer) for j in outer[k + 1:])
    return dict(reproj_px=max(e for _, e in pairs), board_error_mm=float(error),
                depth_mm=float(X[:, 2].mean()), corner_xyz=X[0])
