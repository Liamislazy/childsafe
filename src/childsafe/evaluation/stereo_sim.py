"""Simulated two-camera rig: solid rods near a mouth, rendered as masks with known true distances.

Used to find flaws in vision/stereo.py before real cameras are available. Results describe the
geometry only (perfect segmentation unless noise is asked for); they are NOT system performance.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from childsafe.vision.stereo import StereoCalibration

SIZE = (1280, 720)


def rig(angle_deg=40., distance_mm=900., focal=900.):
    """Camera 1 looks along +z at a target `distance_mm` away; camera 2 orbits it by `angle_deg`."""
    K = np.array([[focal, 0, SIZE[0] / 2], [0, focal, SIZE[1] / 2], [0, 0, 1.]])
    a = math.radians(angle_deg)
    centre = np.array([distance_mm * math.sin(a), 0., distance_mm * (1 - math.cos(a))])
    R, _ = cv2.Rodrigues(np.array([0., a, 0.]))
    return StereoCalibration(K, np.zeros(5), K.copy(), np.zeros(5), R, -R @ centre, SIZE, SIZE, 0., 25.)


def view(cal, X, cam):
    X = np.asarray(X, float).reshape(-1, 3)
    R, T, K, D = (np.eye(3), np.zeros(3), cal.K1, cal.D1) if cam == 1 else (cal.R, cal.T, cal.K2, cal.D2)
    return cv2.projectPoints(X, cv2.Rodrigues(R)[0], np.asarray(T, float).reshape(3, 1), K, D)[0].reshape(-1, 2)


def rod_mask(cal, a, b, radius_mm, cam, head=None):
    """Mask of a round-ended rod from a to b (mm, camera-1 frame), drawn as overlapping discs.

    `head` = (centre, radius) of a ball that hides the parts of the rod behind it.
    """
    mask = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    pts = np.linspace(a, b, 120)
    depth = pts[:, 2] if cam == 1 else (pts @ cal.R.T + cal.T)[:, 2]
    f = (cal.K1 if cam == 1 else cal.K2)[0, 0]
    if head is not None:
        eye = np.zeros(3) if cam == 1 else -cal.R.T @ cal.T
        seen = ~hidden_by(eye, pts, *head)
        pts, depth = pts[seen], depth[seen]
        if not len(pts):
            return mask.astype(bool)
    for (x, y), z in zip(view(cal, pts, cam), depth):
        cv2.circle(mask, (int(round(x)), int(round(y))), max(1, int(round(f * radius_mm / z))), 1, -1)
    return mask.astype(bool)


def hidden_by(eye, pts, centre, radius):
    """Which points lie behind (or inside) the ball as seen from `eye`."""
    d = np.asarray(pts, float).reshape(-1, 3) - eye
    c = np.asarray(centre, float) - eye
    along = np.clip((d @ c) / (d * d).sum(1), 0, 1)
    return np.linalg.norm(d * along[:, None] - c, axis=1) < radius - 1e-6


def rod_distance(p, a, b, radius_mm):
    """True distance (mm) from point p to the rod surface; 0 inside."""
    a, b, p = (np.asarray(v, float) for v in (a, b, p))
    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return max(0., float(np.linalg.norm(p - (a + t * (b - a))) - radius_mm))


def random_rod(rng, mouth, gap_mm, length_mm=140., radius_mm=5., facing=(0., 0., -1.)):
    """A rod whose nearest end is `gap_mm` from the mouth, in front of the face, in a random direction."""
    while True:
        u = rng.normal(size=3); u /= np.linalg.norm(u)
        v = rng.normal(size=3); v /= np.linalg.norm(v)
        if u @ np.asarray(facing) > .1 and v @ u > .2:      # in front of the face, pointing away from it
            a = mouth + u * (gap_mm + radius_mm)
            return a, a + v * length_mm, radius_mm
