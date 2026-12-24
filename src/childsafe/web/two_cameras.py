"""The demo page's second camera (docs/stereo_hai_camera.md).

Both cameras are watched at the same moment by two pipelines that run side by side but share one detector and
one classifier, so memory hardly grows. Each camera keeps its own people and alert history. The page and the
phone follow whichever camera reports the higher level.

With a calibration (scripts/calibrate_stereo.py) MouthDistance also gives the distance from mouth to object in
centimetres. That is shown only: it never raises, lowers or removes an alert.
"""
import copy
import functools
import math
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from statistics import median

import numpy as np

from childsafe.config import ROOT
from childsafe.pipeline import FramePipeline
from childsafe.vision.stereo import MouthCheck, StereoCalibration, mouth_object_distance
from childsafe.vision.two_view import check_pair, main_person, point, unmirror

CALIBRATIONS = ROOT / 'outputs' / 'stereo'
# One camera must answer within 0.5 s (runtime.stale_frame_s) with frames at most 0.5 s apart (temporal.max_gap_s),
# or its history starts over. Two together took 0.34 to 0.52 s from picture to answer (medians of four runs with one
# or two adults per picture; slowest tenth up to 0.72 s) on the demo laptop with its processor held at 68%
# (23/12/2026), so a session with two cameras gets these instead. Chosen for speed only: how they change missed and
# false alarms is not measured.
LIMIT_S, GAP_S = .6, .7


def for_two_cameras(cfg):
    cfg = copy.deepcopy(cfg)
    cfg.setdefault('runtime', {}).update(stale_frame_s=LIMIT_S, extra_work_s=LIMIT_S)
    cfg['temporal']['max_gap_s'] = GAP_S
    # The knife-in-hand vote needs two frames in its window; at this pace the usual 0.5 and 0.6 s would empty it.
    cfg['rules'].update(held_sharp_max_gap_s=GAP_S, held_sharp_window_s=2 * GAP_S)
    return cfg


def _one_at_a_time(function, lock):
    @functools.wraps(function)          # the pipeline reads the name when it counts detector calls
    def call(*args, **kwargs):
        with lock:
            return function(*args, **kwargs)
    return call


def share_networks(pipeline):
    """Two threads may now use this pipeline's networks: one call at a time. The rest runs side by side."""
    lock = threading.RLock()
    for detector in (pipeline.detector, getattr(pipeline, '_lighter', None)):
        for name in ('detect', 'detect_roi'):
            if hasattr(detector, name):
                setattr(detector, name, _one_at_a_time(getattr(detector, name), lock))
    network = getattr(pipeline.classifier, 'base', pipeline.classifier)
    if hasattr(network, 'forward'):
        network.forward = _one_at_a_time(network.forward, lock)
    if getattr(pipeline, 'missed_objects', None) is not None:
        pipeline.missed_objects = _one_at_a_time(pipeline.missed_objects, lock)
    pipeline._lighten = _one_at_a_time(pipeline._lighten, lock)


class SecondCamera:
    """Camera 2's own people, history and session rows. Its rows never mix with camera 1's: the session file is
    what the metrics are computed from, and they are defined for one camera."""

    def __init__(self, first: FramePipeline, cfg):
        share_networks(first)
        self.first = first
        self.pipeline = FramePipeline(cfg, None, detector=first.detector, classifier=first.classifier)
        self.pipeline.provenance = first.provenance
        self.pipeline.missed_objects = first.missed_objects
        self.pipeline._lighten = first._lighten          # late frames of either camera count
        self.worker = ThreadPoolExecutor(1, 'camera-2')
        self.reset()

    def reset(self):
        self.pipeline.reset()
        self.rows, self.slots, self.recording_full = [], {}, False

    def process(self, rgb, t, **timing):
        """Starts camera 2's frame; camera 1's runs meanwhile on the caller's thread."""
        if self.pipeline.detector is not self.first.detector:       # changed to the smaller one, too many late frames
            self.pipeline.detector = self.first.detector
            self.pipeline.second_opinion.use_detector(self.first.detector.weights_file)
        return self.worker.submit(self.pipeline.process, rgb, t, **timing)

    def close(self):
        self.worker.shutdown(wait=True)
        self.pipeline.close()


def _seen(view):
    """(people who count, whether every one of them can be judged)."""
    people = [p for p in view['people'] if not p['ignored_adult']]
    return len(people), bool(people) and all(
        p['level'] > 0 or (p['face'] and p['image_observation'] != 'unobservable') for p in people)


def together(views, *, policy='or'):
    """What the cameras say as one.

    policy='or' (default): higher level wins (backwards compatible).
    policy='failover': when both views can judge the scene, prefer the clearer view instead of
    blind OR (avoiding 2x overlap false alarms); still lets the second camera take over whenever
    camera 1 cannot judge the scene or spots a held sharp object.
    """
    seen = [_seen(v) for v in views]
    most = max(n for n, _ in seen)
    judged = [sure and n == most for n, sure in seen]
    if policy == 'failover' and len(views) == 2 and judged[0] and judged[1]:
        from childsafe.vision.multiview_fusion import is_held_sharp_reason
        if any(v['level'] >= 2 and is_held_sharp_reason(v.get('reason', '')) for v in views):
            lead = max(range(len(views)), key=lambda i: (views[i]['level'], -i))
        else:
            lead = 0
    else:
        lead = max(range(len(views)), key=lambda i: (views[i]['level'], judged[i], views[i]['green'], -i))
    view = views[lead]
    return dict(lead=lead, conclusive=view['level'] > 0 or judged[lead],
                **{k: view[k] for k in ('level', 'level_name', 'reason', 'green', 'observation', 'caregiver_action')})


# ---------- distance in centimetres, only with a calibration ----------
WHY_NOT = {
    'object mask not reliable': 'chưa thấy rõ đường viền vật',
    'cameras name different objects': 'hai camera gọi tên vật khác nhau',
    'object association is ambiguous between cameras': 'có nhiều vật hoặc chưa rõ vật của ai',
    'object not seen by both cameras': 'chưa thấy vật ở cả hai camera',
    'object mask touches the image edge': 'vật bị cắt ở mép hình',
    'frames too far apart in time': 'hai hình không cùng lúc',
    'mouth not seen by both cameras': 'chưa thấy miệng ở cả hai camera',
    'mouth not seen by camera 1': 'camera 1 chưa thấy miệng',
    'mouth points disagree between cameras': 'vị trí miệng ở hai camera không khớp',
    'the two masks are not the same whole object': 'hai camera thấy hai phần khác nhau của vật',
}


def newest_calibration(folder=CALIBRATIONS):
    files = [p for p in Path(folder).glob('*.json') if not p.name.endswith('.meta.json')]
    return max(files, key=lambda p: p.stat().st_mtime, default=None)


def fitted_to(cal: StereoCalibration, sizes):
    """The calibration for images of these sizes; None when a camera now gives another picture shape."""
    out = {}
    for i, (w, h) in enumerate(sizes, 1):
        w0, h0 = getattr(cal, f'size{i}')
        if abs(w / h - w0 / h0) > .01:
            return None
        s = w / w0
        K = np.array(getattr(cal, f'K{i}'), float)
        K[:2, :2] *= s
        K[:2, 2] = (K[:2, 2] + .5) * s - .5
        out.update({f'K{i}': K, f'size{i}': (w, h)})
    return replace(cal, **out)


class MouthDistance:
    """Mouth to held object in centimetres, from both cameras. Not tried on real cameras yet."""
    MAX_REPROJ_PX = 8.          # the stereo check's own starting value, untuned

    def __init__(self, path, near_mm=40.):
        self.path, self.near_mm = Path(path), near_mm
        self.name, self.cal = self.path.stem, StereoCalibration.load(path)
        self.made = time.strftime('%d/%m %H:%M', time.localtime(self.path.stat().st_mtime))
        self.checks = {}
        self.reset()

    def reset(self):
        self.recent, self.misfit = deque(maxlen=5), deque(maxlen=30)
        for check in self.checks.values():
            if check is not None:
                check.anchor = None

    def _check(self, sizes):
        if sizes not in self.checks:
            cal = fitted_to(self.cal, sizes)
            self.checks[sizes] = cal and MouthCheck(cal, self.near_mm, self.MAX_REPROJ_PX)
        return self.checks[sizes]

    def __call__(self, t, outs, inputs, sizes, gap_s):
        """outs, inputs: each pipeline's result and geometry_inputs for the mirrored frames of one moment."""
        check = self._check(tuple(sizes))
        if check is None:
            return dict(cm=None, at_least_cm=None, problem=f'Hình của camera khác tỉ lệ với lần hiệu chuẩn "{self.name}". Cần hiệu chuẩn lại.')
        rows = [main_person(outs[0]), main_person(outs[1]) or main_person(outs[1], need_mouth=False)]
        ids = tuple((row or {}).get('person_id') for row in rows)
        rows, seen = zip(*(unmirror(row, given.get(row['person_id'], (None, ())) if row else (None, ()), size[0])
                           for row, given, size in zip(rows, inputs, sizes)))
        pair = check_pair(check, t, ids, rows, seen, gap_s, point(rows[1], 'mouth'))
        r = pair['anchor']
        both = pair['both']
        tip = mouth_object_distance(check.cal, point(rows[0], 'mouth'), point(rows[1], 'mouth'),
                                    point(rows[0], 'object_tip'), point(rows[1], 'object_tip'), self.MAX_REPROJ_PX)
        if math.isfinite(tip['stereo_mouth_reproj_px']):
            self.misfit.append(tip['stereo_mouth_reproj_px'])
        if tip['stereo_ok']:
            self.recent.append((t, tip['stereo_d_mm']))
        near = [d for at, d in self.recent if 0 <= t - at <= 1.]
        far = r['verdict'] == 'far' and math.isfinite(r['hull_mm'])
        problem = ''
        if len(self.misfit) == self.misfit.maxlen and median(self.misfit) > self.MAX_REPROJ_PX:
            near, far = [], False
            problem = (f'Hai camera không khớp với lần hiệu chuẩn "{self.name}" ({self.made}). '
                       'Thử đổi chỗ camera 1 và camera 2; nếu đã xê dịch camera thì hiệu chuẩn lại.')
        stereo_both = dict(
            verdict='unknown' if problem else both['verdict'],
            hull_mm=both['hull_mm'],
            support_3d=bool(both.get('support_3d', True)),
            reason=problem or both['reason'],
        )
        return dict(cm=round(median(near) / 10, 1) if near else None, at_least_cm=round(r['hull_mm'] / 10, 1) if far else None,
                    waiting=WHY_NOT.get(r['reason'], 'chưa đủ dữ liệu') if not near and not far else '', problem=problem,
                    stereo_both=stereo_both)
