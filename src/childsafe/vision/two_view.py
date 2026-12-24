"""One person seen by two calibrated cameras: which rows, points and masks go into the stereo check.

Shared by scripts/stereo_probe.py (the measuring tool) and the two-camera demo page.
"""
import math

from childsafe.vision.names import UNCLEAR
from childsafe.vision.stereo import hand_region


def main_person(out, need_mouth=True):
    """Feature row of the person with the biggest face (one person is expected)."""
    rows = [r for r in out['feature_rows'] if r.get('tracked', True) and (r.get('mouth_visible') or not need_mouth)]
    if not rows:
        return None
    return max(rows, key=lambda r: r.get('face_width', 0) or 0)   # nearest face = largest


def point(row, prefix):
    if row is None:
        return (math.nan, math.nan)
    return (float(row.get(prefix + '_x', math.nan)), float(row.get(prefix + '_y', math.nan)))


def occlusion_region(row, hands, size):
    region = hand_region(hands, size)
    # The face ROI comes from face landmarks in original image coordinates. It can be
    # present even when the mouth is rejected because the head is turned.
    if row and row.get('face_ok'):
        bounds = [row.get(f'quality_roi_{key}', math.nan) for key in ('x0', 'y0', 'x1', 'y1')]
        if all(math.isfinite(value) for value in bounds):
            x0, y0, x1, y1 = map(int, bounds)
            x0, y0 = max(0, x0), max(0, y0)
            x1, y1 = min(size[0], x1), min(size[1], y1)
            if x0 < x1 and y0 < y1:
                region[y0:y1, x0:x1] = True
    return region


def check_pair(checker, t, person, rows, seen, gap, mouth2, *, same_label_only=False, require_mask_stable=False):
    """Prepare the same conservative evidence for both stereo verdicts."""
    labels = [(row or {}).get('object_label') or '' for row in rows]
    count_key = 'same_label_objects' if same_label_only else 'scene_objects'
    single_object_per_view = all(
        row and row.get(count_key, row.get('scene_objects')) == 1 and row.get('assigned_objects') == 1
        and not row.get('association_ambiguous')
        for row in rows
    )
    score_ok = all(
        row and row.get('mask_reliable') and row.get('frame_valid', True)
        and (not require_mask_stable or row.get('mask_temporally_stable', True))
        for row in rows
    )
    return checker.update(
        t, person, point(rows[0], 'mouth'), mouth2, seen[0][0], seen[1][0], gap,
        hidden1=occlusion_region(rows[0], seen[0][1], checker.cal.size1),
        hidden2=occlusion_region(rows[1], seen[1][1], checker.cal.size2),
        score_ok=score_ok,
        same_name=labels[0] not in ('', UNCLEAR) and labels[0] == labels[1],
        single_object_per_view=single_object_per_view,
    )


def unmirror(row, seen, width):
    """The page sends mirrored images; the calibration was made with unmirrored ones."""
    if row is None:
        return None, seen
    mask, hands = seen
    row = dict(row)
    for key in ('mouth_x', 'object_tip_x'):
        row[key] = width - 1 - float(row.get(key, math.nan))
    x0, x1 = row.get('quality_roi_x0', math.nan), row.get('quality_roi_x1', math.nan)
    row.update(quality_roi_x0=width - x1, quality_roi_x1=width - x0)
    flipped = []
    for hand in hands:
        hand = hand.copy()
        hand[:, 0] = width - 1 - hand[:, 0]
        flipped.append(hand)
    return row, (None if mask is None else mask[:, ::-1], flipped)
