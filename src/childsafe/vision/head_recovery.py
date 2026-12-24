"""Dim-light contrast normalization and elevated/tilted head-crop recovery for face landmarks.

Directly targets the two primary face-loss modes identified in elevated-camera analysis:
  1. Small / pitched faces in the upper half of a YOLO person box (BlazeFace short-range limit).
  2. Dim evening lighting where MediaPipe Face Landmarker misses low-contrast faces.

Applies LAB L-channel CLAHE only when luminance is low, crops the upper head zone of the person
box, upscales cleanly, and optionally searches bounded roll angles (0, -20, +20 deg), mapping any
recovered landmarks back to exact original-image coordinates with sub-pixel inverse affinity.
"""
from __future__ import annotations

import time
import cv2
import numpy as np


def enhance_dim_rgb(rgb: np.ndarray, *, min_luma: float = 75.0, clip_limit: float = 2.5) -> tuple[np.ndarray, bool]:
    """Apply LAB L-channel CLAHE only when the crop is dim (`mean_luma < min_luma`)."""
    if rgb.size == 0:
        return rgb, False
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    luma = float(lab[:, :, 0].mean())
    if luma >= min_luma:
        return rgb, False
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(4, 4))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), True


def head_crop_box(person_box: tuple[int, int, int, int], width: int, height: int,
                  top_frac: float = 0.48, pad_x_frac: float = 0.12) -> tuple[int, int, int, int]:
    """Upper-head bounding box derived strictly from a YOLO person box."""
    x0, y0, x1, y1 = person_box
    bw, bh = max(1, x1 - x0), max(1, y1 - y0)
    hx0 = max(0, int(round(x0 - bw * pad_x_frac)))
    hx1 = min(width, int(round(x1 + bw * pad_x_frac)))
    hy0 = max(0, int(round(y0 - bh * 0.05)))
    hy1 = min(height, int(round(y0 + bh * top_frac)))
    return hx0, hy0, max(hx0 + 1, hx1), max(hy0 + 1, hy1)


def rotate_image(rgb: np.ndarray, angle_deg: float) -> tuple[np.ndarray, np.ndarray]:
    """Rotate `rgb` around its center by `angle_deg` (CCW) and return (rotated_rgb, inv_2x3)."""
    h, w = rgb.shape[:2]
    center = (w / 2.0, h / 2.0)
    M = cv2.getRotationMatrix2D(center, float(angle_deg), 1.0)
    inv = cv2.invertAffineTransform(M)
    if abs(angle_deg) < 1e-6:
        return rgb, inv
    rotated = cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return rotated, inv


def map_points_to_original(points: np.ndarray, inv_rot: np.ndarray,
                           crop_box: tuple[int, int, int, int], scale: float) -> np.ndarray:
    """Invert rotation, upscale, and crop offset back to exact original-image pixel coordinates."""
    pts = np.asarray(points, dtype=np.float64).copy()
    xy = pts[:, :2]
    ones = np.ones((len(xy), 1), dtype=np.float64)
    unrot = np.hstack([xy, ones]) @ inv_rot.T
    pts[:, 0] = unrot[:, 0] / max(scale, 1e-9) + crop_box[0]
    pts[:, 1] = unrot[:, 1] / max(scale, 1e-9) + crop_box[1]
    if pts.shape[1] >= 3:
        pts[:, 2] = pts[:, 2] / max(scale, 1e-9)
    return pts


def recover_face_in_person_box(detector, rgb: np.ndarray, person_box: tuple[int, int, int, int],
                               t: float, cfg: dict, deadline: float | None = None):
    """Try upper-head crop + optional CLAHE + bounded roll angles to recover a missed face.

    Returns (face_landmarks_original_coords or None, meta_dict).
    """
    h, w = rgb.shape[:2]
    budget = float(cfg.get('head_recovery_budget_s', 0.04))
    if deadline is not None and deadline - time.perf_counter() < budget:
        return None, dict(attempted=False, enhanced=False, angle=0.0)

    crop = head_crop_box(
        person_box, w, h,
        top_frac=float(cfg.get('head_recovery_top_frac', 0.48)),
    )
    patch = rgb[crop[1]:crop[3], crop[0]:crop[2]]
    if patch.shape[0] < 16 or patch.shape[1] < 16:
        return None, dict(attempted=False, enhanced=False, angle=0.0)

    target_px = float(cfg.get('head_recovery_target_px', 320.0))
    longest = max(patch.shape[:2])
    scale = min(target_px / longest, float(cfg.get('head_recovery_max_scale', 4.0))) if longest < target_px else 1.0
    if scale > 1.0:
        patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)

    enhanced = False
    if cfg.get('head_recovery_clahe', True):
        patch, enhanced = enhance_dim_rgb(patch, min_luma=float(cfg.get('head_recovery_min_luma', 75.0)))

    angles = tuple(cfg.get('head_recovery_angles', (0.0, -20.0, 20.0)))
    detect_fn = getattr(detector, 'detect_face', None) or detector.detect
    for angle in angles:
        if deadline is not None and deadline - time.perf_counter() < budget * 0.5:
            break
        rot_img, inv_rot = rotate_image(patch, float(angle))
        try:
            res = detect_fn(np.ascontiguousarray(rot_img), t)
        except Exception:
            continue
        face = getattr(res, 'face', None)
        if face is not None:
            orig = map_points_to_original(face, inv_rot, crop, scale)
            cx, cy = float(orig[:, 0].mean()), float(orig[:, 1].mean())
            if person_box[0] <= cx <= person_box[2] and person_box[1] <= cy <= person_box[3]:
                return orig, dict(attempted=True, enhanced=enhanced, angle=float(angle))
    return None, dict(attempted=True, enhanced=enhanced, angle=0.0)
