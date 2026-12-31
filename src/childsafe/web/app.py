"""Local web demo: compare two Module A checkpoints (e.g. standard vs A5-robust) on the same
webcam frames, each with its own alert processor, plus a photo-upload tester.

Privacy: the server listens on 127.0.0.1 only, frames are processed in memory and never
written to disk. Run with scripts/web_demo.py.
"""
from __future__ import annotations

import base64
import asyncio
import functools
import io
import math
import threading
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from PIL import Image,UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from childsafe.alerts.escalation import CautionEscalation, escalation_text
from childsafe.alerts.processor import CAUTION, DANGER, LEVEL_NAMES, NORMAL, AlertProcessor
from childsafe.data.corruptions import KINDS, corrupt
from childsafe.vision.geometry import MOUTH, GeometryExtractor
from childsafe.vision.landmarks import LandmarkDetector
from childsafe.classifier.memory import with_memory
from childsafe.vision.object_classifier import ObjectClassifier, hand_crop_box
from childsafe.vision.elevated import ElevatedQuality
from childsafe.pipeline import FramePipeline
from childsafe.vision.tracking import iou
from childsafe.runtime.browser import BrowserLease, FrameRejected, SessionEpoch
from childsafe.web.labels import AGE_GROUPS, CLASS_NAMES, HARM_NAMES, food_name, object_name, reason_vi, shown_name
from childsafe.evaluation.sessions import file_hash,config_hash,code_hash
from childsafe.product import product_scope, caregiver_action
from childsafe.web.two_cameras import MouthDistance, SecondCamera, for_two_cameras, newest_calibration, together
from childsafe.web.simulation import PHONE_MIN_GAP_S, SCENES, phone_message, scenes_for_page

STATIC = Path(__file__).parent / "static"


def _nan_to_none(x):
    return None if isinstance(x, float) and (math.isnan(x) or math.isinf(x)) else x


def _held_box(pipeline, pid):
    """Box of the object the pipeline associated with this person (the one the classifier named)."""
    state = getattr(pipeline, 'states', {}).get(pid)
    box = state.get('object_box') if state is not None else None
    return [round(float(v), 1) for v in box] if box is not None else None


def _thumb(rgb: np.ndarray, size: int = 160) -> str:
    im = Image.fromarray(rgb)
    im.thumbnail((size, size))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=80)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _decode(body: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(body)) as image:
        if image.width*image.height > 12_000_000:
            raise ValueError('decoded image exceeds pixel limit')
        return np.asarray(image.convert("RGB"))


def _displayed_people(persons):
    """People detected in this frame, plus held IDs (briefly missed) only when no detected person
    is at the same place. Otherwise a person who got a new ID was shown twice ("ghost" cards)."""
    seen = [p for p in persons if p.get('visible', True)]
    def near(held, other):
        hb, ob = held.get('box'), other.get('box')
        if hb is None or ob is None:
            return True
        cx, cy = (ob[0]+ob[2])/2, (ob[1]+ob[3])/2
        return iou(hb, ob) > 0 or (hb[0] <= cx <= hb[2] and hb[1] <= cy <= hb[3])
    held = [p for p in persons if not p.get('visible', True) and not any(near(p, o) for o in seen)]
    return seen + held


def _prediction_status(obj, threshold):
    if obj is None:
        return 'none'
    p = obj['p_unsafe_cal']
    # Same rule as alerts/processor.py: "knife or fork, not sure which" is still dangerous.
    if (not math.isfinite(p) or not math.isfinite(obj.get('obj_conf',math.nan)) or
            max(p,1-p) < threshold or (obj['obj_conf'] < threshold and p < threshold) or
            obj.get('obj_class') in ('other','unknown','empty_hand') or obj.get('p_unknown_cal',0) >= .5):
        return 'uncertain'
    return 'unsafe' if p >= .5 else 'safe'


class Demo:
    def __init__(self, cfg: dict, models: dict[str, str]):
        self.cfg = cfg
        self.lock = threading.Lock()
        lc = cfg["landmarks"]
        self.detector = LandmarkDetector(cfg["paths"]["face_model"], cfg["paths"]["hand_model"],
                                         lc["num_hands"], lc["min_face_conf"], lc["min_hand_conf"])
        self.classifiers = {name: ObjectClassifier(path) for name, path in models.items()}
        self.paths = models
        self.t0 = time.perf_counter()
        self.reset()

    def reset(self):
        self.geometry = GeometryExtractor()
        self.quality = ElevatedQuality(self.cfg.get('quality',{}))
        self.processors = {name: AlertProcessor(self.cfg) for name in self.classifiers}

    def _crop(self, rgb, f, mode):
        h, w = rgb.shape[:2]
        if mode == "full":
            return None
        if mode == "center":
            s = int(min(h, w) * 0.6)
            return ((w - s) // 2, (h - s) // 2, (w + s) // 2, (h + s) // 2)
        return hand_crop_box(f, w, h, self.cfg["cascade"]["crop_scale"])

    def frame(self, body: bytes, kind: str, severity: int, mode: str) -> dict:
        rgb = _decode(body)
        if kind in KINDS and severity > 0:
            rgb = corrupt(rgb, kind, severity, seed=int(time.time() * 1000) % (1 << 30))
        with self.lock:
            t = time.perf_counter() - self.t0
            t_start = time.perf_counter()
            lm = self.detector.detect(rgb, t)
            f = self.geometry(lm)
            f.update(self.quality.measure(rgb,lm,f))
            # This comparator has landmarks/classifiers but no instance detector or
            # per-person associations. Never treat its hand crops as contact evidence.
            f.update(schema_version=2,detector_ok=False,classifier_ok=True,calibrated=False,
                     object_coverage=False,proximity_evidence=False)
            f['quality_reasons'].append('classifier comparison only; no object-mask runtime')
            box = self._crop(rgb, f, mode)
            classify = mode != "hand" or box is not None
            crop = rgb if box is None else rgb[box[1]:box[3], box[0]:box[2]]
            out = {"width": rgb.shape[1], "height": rgb.shape[0], "box": box,
                   "face": lm.face is not None, "hands": [h[:, :2].round(1).tolist() for h in lm.hands],
                   "mouth": lm.face[MOUTH, :2].mean(0).round(1).tolist() if lm.face is not None else None,
                   "crop": _thumb(crop) if classify else None, "models": {}}
            for name, clf in self.classifiers.items():
                obj = clf(rgb, box) if classify else None
                res = self.processors[name].step(f, obj)
                out["models"][name] = {
                    'level':res['level'],'level_name':LEVEL_NAMES[res['level']],
                    'reason':'; '.join(x for x in [res['reason'],*res['observation_reasons']] if x),
                    "d": _nan_to_none(res["d"]), "near": bool(res["near"]), "dwell": res["dwell"],
                    'lost_near':bool(res['lost_near']),
                    'obj_status':_prediction_status(obj,self.cfg['calibration']['reject_threshold']),
                    'observation':res['observation'],'green':res['green'],
                    'observation_reasons':res['observation_reasons'],
                    "p_unsafe": obj["p_unsafe_cal"] if obj else None,
                    "top3": obj["top3"] if obj else [],
                }
            out["ms"] = round((time.perf_counter() - t_start) * 1000, 1)
        return out


class RuntimeDemo(Demo):
    """One full multi-person runtime for live camera frames (the photo-test tab was removed)."""
    def __init__(self, cfg, models):
        if not models:
            raise ValueError('A live checkpoint is required')
        self.cfg, self.lock = cfg, threading.Lock()
        self.live_name = next(iter(models))            # only the live model is loaded
        self.paths = {self.live_name: models[self.live_name]}
        self.classifiers = {self.live_name: with_memory(ObjectClassifier(self.paths[self.live_name]), cfg)}
        self.pipeline = FramePipeline(cfg, None, classifier=self.classifiers[self.live_name])
        self.pipeline.change_detector_when_late()
        # The pipeline selects the active CPU/GPU weights. Do not replace its hash
        # with the configured CPU model when automatic selection used s/m on CUDA.
        self.provenance = dict(self.pipeline.provenance,
                               classifier_sha256=file_hash(models[self.live_name]))
        self.pipeline.provenance = self.provenance
        self.t0 = time.perf_counter()
        self.rows = []
        self.annotations, self.open_annotation = [], None
        self.recording_full = False
        self.prev_frame_t = None
        self.notifier = None    # childsafe.notify.PhoneNotifier when phone alerts are configured
        self.hardware_hub = None  # optional childsafe.hardware.ArduinoHubNotifier (USB-Serial backup)
        self.second, self.distance = None, None     # camera 2 and its calibration, once the page asks for them

    def reset(self):
        self.pipeline.reset()
        self.rows = []
        self.annotations, self.open_annotation = [], None
        self.recording_full = False
        self.prev_frame_t = None
        self.slots = {}
        if getattr(self, 'escalation', None) is not None:
            self.escalation.reset()
        for part in (getattr(self, 'second', None), getattr(self, 'distance', None), getattr(self, '_fusion', None)):
            if part is not None:
                part.reset()

    def add_second_camera(self):
        """Load what a second camera needs (once; about a second), and the newest calibration if there is one."""
        with self.lock:
            if self.second is None:
                self.second = SecondCamera(self.pipeline, for_two_cameras(self.cfg))
            path, self.distance = newest_calibration(), None
            try:
                self.distance = path and MouthDistance(path)
            except (OSError, ValueError, KeyError) as exc:
                return {'calibration': None, 'error': f'Không đọc được file hiệu chuẩn {path.name} ({type(exc).__name__}).'}
            return {'calibration': path and self.distance.name, 'made': path and self.distance.made}

    def use_cameras(self, count):
        """Limits for a new session (reset() follows); returns how old a frame may get."""
        cfg = self.second.pipeline.cfg if count == 2 else self.cfg
        with self.lock:
            self.cameras = count
            if getattr(getattr(self, 'pipeline', None), 'cfg', cfg) is not cfg:
                self.pipeline.cfg = cfg
                self.pipeline.provenance = self.provenance = dict(self.provenance, config_sha256=config_hash(cfg))
                if self.second is not None:
                    self.second.pipeline.provenance = self.provenance
        return cfg.get('runtime',{}).get('stale_frame_s',.25)

    def _slot(self, shown_ids, view=None):
        """Short display number per person (1, 2, ...). Internal track IDs never repeat (alert
        history must not pass between people), so they keep climbing; the page shows a slot that is
        freed when the person is no longer shown and reused for the next one."""
        view = view or self
        slots = getattr(view, 'slots', None)
        if slots is None:
            slots = view.slots = {}
        for pid in [k for k in slots if k not in shown_ids]:
            del slots[pid]
        for pid in shown_ids:
            if pid not in slots:
                used = set(slots.values())
                slots[pid] = next(n for n in range(1, len(used) + 2) if n not in used)
        return slots

    def session_csv(self, camera=1):
        import pandas as pd
        with self.lock:
            return pd.DataFrame((self if camera == 1 else self.second).rows).to_csv(index=False)

    def close(self):
        if getattr(self, 'notifier', None) is not None:
            self.notifier.close()
        if getattr(self, 'hardware_hub', None) is not None:
            self.hardware_hub.close()
        if getattr(self, 'second', None) is not None:
            self.second.close()
        self.pipeline.close()

    def frame(self, body, kind, severity, mode, *, deadline=None, frame_age_s=0.,
              sequence=None,capture_t=None,clock_uncertainty_s=None,session_epoch=None):
        decode_start=time.perf_counter()
        rgb = _decode(body)
        decode_s=time.perf_counter()-decode_start
        if kind in KINDS and severity > 0:
            rgb = corrupt(rgb, kind, severity, seed=int(time.time()*1000) % (1 << 30))
        with self.lock:
            if session_epoch is not None:
                with session_epoch.publication():
                    pass  # reject cancelled/expired work before touching the pipeline
            t = time.perf_counter()-self.t0
            # Real spacing between frames (server work + browser round trip). This, not server time
            # alone, is what the alert processor compares with temporal.max_gap_s.
            prev = getattr(self, 'prev_frame_t', None)
            frame_gap = t-prev if prev is not None else 0.
            scene, _, out = self.pipeline.process(rgb, t, frame_age_s=frame_age_s,
                                                 processing_deadline=deadline)
            out['decode_s']=decode_s
            if session_epoch is not None:
                try:
                    with session_epoch.publication():
                        return self._publish_frame(rgb,scene,out,t,frame_gap,sequence,capture_t,clock_uncertainty_s)
                except FrameRejected:
                    # In-flight model work cannot be interrupted safely. Discard its logical
                    # state and publish no rows; preserve the exported recording's epoch.
                    self.pipeline.reset(self.pipeline.session_id)
                    raise
            return self._publish_frame(rgb,scene,out,t,frame_gap,sequence,capture_t,clock_uncertainty_s)

    def frame_pair(self, bodies, kind, severity, *, gap_s, deadline=None, frame_age_s=0.,
                   sequence=None,capture_t=None,clock_uncertainty_s=None,session_epoch=None):
        """One moment seen by both cameras. If camera 2's side fails, camera 1's result still stands."""
        decode_start = time.perf_counter()
        frames = [_decode(body) for body in bodies]
        if kind in KINDS and severity > 0:
            frames = [corrupt(rgb, kind, severity, seed=int(time.time()*1000) % (1 << 30)) for rgb in frames]
        decode_s = time.perf_counter()-decode_start
        stamp = (sequence,capture_t,clock_uncertainty_s)
        with self.lock:
            if session_epoch is not None:
                with session_epoch.publication():
                    pass
            t = time.perf_counter()-self.t0
            prev = getattr(self, 'prev_frame_t', None)
            frame_gap = t-prev if prev is not None else 0.
            timing = dict(frame_age_s=frame_age_s, processing_deadline=deadline)
            start = time.perf_counter()
            other = self.second.process(frames[1], t, **timing)
            try:
                scene, _, out = self.pipeline.process(frames[0], t, **timing)
            finally:
                failure = other.exception()          # waits: both must be done before anything is published or reset
            out['decode_s'] = decode_s
            parts = [(frames[0],scene,out)]
            if failure is None:
                scene2, _, out2 = other.result()
                out2['decode_s'] = decode_s
                parts.append((frames[1],scene2,out2))
            distance = None
            try:
                with (session_epoch.publication() if session_epoch is not None else nullcontext()):
                    self.prev_frame_t = t
                    views = [self._describe(rgb,scene,out,frame_gap,*stamp,view=view)
                             for view,(rgb,scene,out) in zip((self,self.second),parts)]
                    if self.distance is not None and len(parts) == 2 and not any(v['expired'] for v in views):
                        try:
                            distance = self.distance(t, [out for _,_,out in parts],
                                [self.pipeline.geometry_inputs,self.second.pipeline.geometry_inputs],
                                [(v['width'],v['height']) for v in views], gap_s)
                        except Exception as exc:         # shown next to the alerts, so it must never stop them
                            distance = {'cm':None,'at_least_cm':None,'problem':f'Không đo được cm ({type(exc).__name__}).'}
                    policy = self.cfg.get('runtime', {}).get('two_camera_policy', 'or')
                    if policy == 'stereo_failover' and len(views) == 2:
                        from childsafe.vision.multiview_fusion import MultiViewFusionEngine, ViewReading
                        fusion = getattr(self, '_fusion', None)
                        if fusion is None:
                            fusion = self._fusion = MultiViewFusionEngine(policy='stereo_failover', confirm_frames=2)
                        def _fw(out):
                            return max((float(r['face_width']) for r in out.get('feature_rows', [])
                                        if r.get('face_width') is not None and math.isfinite(float(r['face_width']))),
                                       default=0.)
                        vr = [ViewReading(i, v['level'], parts[i][2].get('reason', ''), v['observation'],
                                          _fw(parts[i][2]), v['green'])
                              for i, v in enumerate(views)]
                        fused = fusion.step(t, vr[0], vr[1], (distance or {}).get('stereo_both'))
                        lead_v = views[fused['lead']]
                        overall = dict(
                            lead=fused['lead'],
                            conclusive=fused['level'] > 0 or lead_v['observation'] != 'unobservable',
                            level=fused['level'],
                            level_name=LEVEL_NAMES.get(fused['level'], lead_v['level_name']),
                            reason=fused['reason'] if fused['vetoed_2d_overlap'] else lead_v['reason'],
                            green=fused['level'] == 0 and lead_v['observation'] == 'observable',
                            observation=fused['observation'],
                            caregiver_action=caregiver_action(fused['level'], fused['observation'],
                                                              fused['level'] == 0 and lead_v['observation'] == 'observable'),
                            vetoed_2d_overlap=fused['vetoed_2d_overlap'],
                            stereo_confirmed_far=fused['stereo_confirmed_far'],
                        )
                        if fused['vetoed_2d_overlap']:
                            chosen = dict(parts[fused['lead']][2], level=0, notify_level=0, notify=False, reason=fused['reason'])
                        else:
                            chosen = parts[fused['lead']][2]
                    else:
                        overall = together(views, policy='failover' if policy == 'failover' else 'or')
                        if policy == 'failover':
                            chosen = parts[overall['lead']][2]
                        else:
                            chosen = max((out for _,_,out in parts), key=lambda out: out.get('notify_level', out['level']))
                    escalation, trouble = self._alert(chosen, t)
            except FrameRejected:
                for pipeline in (self.pipeline, self.second.pipeline):
                    pipeline.reset(pipeline.session_id)
                raise
            views[0]['limitations'] += trouble
            if policy == 'stereo_failover':
                notify_flag = False if overall.get('vetoed_2d_overlap') else views[overall['lead']]['notify']
            elif policy == 'failover':
                notify_flag = views[overall['lead']]['notify']
            else:
                notify_flag = any(v['notify'] for v in views)
            result = {'t':t,'runtime_session_id':self.pipeline.session_id,'views':views,'overall':overall,
                      'escalated':escalation.active,'escalate_after_s':escalation.after_s,
                      'camera2_error':type(failure).__name__ if failure is not None else '',
                      'notify':notify_flag,'expired':all(v['expired'] for v in views),
                      'distance':distance,'frame_gap_ms':round(frame_gap*1000,1),'max_gap_ms':views[0]['max_gap_ms'],
                      'ms':round((time.perf_counter()-start)*1000,1)}
            return result

    def _publish_frame(self,rgb,scene,out,t,frame_gap,sequence,capture_t,clock_uncertainty_s):
        self.prev_frame_t = t
        result = self._describe(rgb,scene,out,frame_gap,sequence,capture_t,clock_uncertainty_s)
        escalation, trouble = self._alert(out, t)
        result['limitations'] += trouble
        return {'t':t, **result, 'escalated':escalation.active, 'escalate_after_s':escalation.after_s}

    def _describe(self,rgb,scene,out,frame_gap,sequence,capture_t,clock_uncertainty_s,view=None):
        """Record one camera's rows and say what the page shows. `view` holds that camera's pipeline and history."""
        view = view or self
        pipeline = view.pipeline
        alerts = {p['person_id']: p for p in out['persons']}
        for row in out['feature_rows']:
            alert = alerts.get(row.get('person_id'), {})
            row.update(browser_sequence=sequence,browser_capture_t=capture_t,
                       clock_uncertainty_s=clock_uncertainty_s,decode_s=out.get('decode_s',0.),
                       processed_gap_s=frame_gap,
                       alert_level=alert.get('level',''),alert_reason=alert.get('reason',''))   # what the page showed
        if not view.recording_full:
            if len(view.rows)+len(out['feature_rows']) <= 100000:
                view.rows.extend(dict(row) for row in out['feature_rows'])
            else:
                view.recording_full = True
        people = []
        shown = _displayed_people(out['persons'])
        slots = self._slot([p['person_id'] for p in shown], view)
        for person in shown:
            pid = person['person_id']
            lm = scene.people.get(pid)
            features = next((f for f in out['feature_rows'] if f['person_id'] == pid), {})
            people.append({
                'id': slots[pid], 'track_id': pid, 'box': scene.boxes.get(pid),
                'caregiver_action':caregiver_action(person['level'], person['observation'], person['green']),
                'level': person['level'], 'level_name': LEVEL_NAMES[person['level']],
                'observation': person['observation'], 'green': person['green'],
                'age_group': person.get('age_group', 'unknown'),
                'age_name': AGE_GROUPS.get(person.get('age_group', 'unknown'), 'chưa rõ tuổi'),
                'ignored_adult': bool(person.get('ignored_adult')),
                # What happens when this object is at the mouth (object_harm); '' = not known to be harmless.
                'harm': HARM_NAMES.get(person.get('object_harm', ''), ''),
                # '' when nothing is held or it is not food.
                'food': food_name(person.get('food', '')),
                'eating': bool(person.get('eating')),
                'face_body_ratio': _nan_to_none(features.get('face_body_ratio', math.nan)),
                'face_body_median': _nan_to_none(features.get('face_body_median', math.nan)),
                'age_samples': int(features.get('age_samples', 0) or 0),
                'image_observation':person['image_observation'],
                'validation_status':person['validation_status'], 'object_scope':person['object_scope'],
                'reason': reason_vi(person['reason']), 'reasons': [reason_vi(r) for r in person['observation_reasons']],
                'face': bool(lm is not None and lm.face is not None),
                'mouth_visible': bool(features.get('mouth_visible')),
                'hands': [h[:,:2].round(1).tolist() for h in lm.hands] if lm else [],
                'hand_roi_attempted':bool(features.get('hand_roi_attempted')),
                'hand_roi_found':int(features.get('hand_roi_found',0)),
                'hand_roi_error':features.get('hand_roi_error',''),
                'mouth': lm.face[MOUTH,:2].mean(0).round(1).tolist() if lm is not None and lm.face is not None else None,
                # Show each model's prediction independently; an old crop's "other"
                # must not replace the category of the localized detector region.
                'object': shown_name(features.get('object_label')) or ('vật trong tay' if features.get('object_present') else ''),
                'yolo_label': shown_name(features.get('object_label', '')),
                'object_name': object_name(features.get('object_label', ''), features.get('object_name', '')),
                'finer': bool(features.get('object_name')),
                'class_name': CLASS_NAMES.get(person['obj_class'], person['obj_class']),
                'mask_reliable': bool(features.get('mask_reliable')),
                'object_localized':bool(features.get('object_present')),
                'object_box':_held_box(pipeline,pid) if features.get('object_present') else None,
                'mask_temporally_stable':bool(features.get('mask_temporally_stable')),
                'candidate_localization':features.get('candidate_localization',''),
                'object_mask_pixels':features.get('object_mask_pixels',0),
                'class': person['obj_class'], 'status': person['obj_status'],
                'hazard_status':person['hazard_status'], 'hazard_type':person['hazard_type'],
                'hazard_source':person.get('hazard_source', 'none'),
                'object_confidence':_nan_to_none(features.get('object_conf', math.nan)),
                'p_unsafe': _nan_to_none(person['p_unsafe']),
                'd': _nan_to_none(person['d']), 'd_source': person.get('risk_distance_source', 'none'),
                'd_hand': _nan_to_none(features.get('d_hand', math.nan)),
                'd_object': _nan_to_none(features.get('d_object', math.nan)),
                'near': bool(person['near']),
                'dwell': person['dwell'], 'notify': bool(person['notify'])})
        objects = []
        for obj in scene.objects:
            polygon = []
            if obj.mask is not None:
                import cv2
                contours, _ = cv2.findContours(obj.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    contour = max(contours, key=cv2.contourArea)
                    polygon = cv2.approxPolyDP(contour, .003*cv2.arcLength(contour, True), True)[:,0,:].tolist()
            objects.append({'label':shown_name(obj.label), 'name':object_name(obj.label, obj.name), 'confidence':obj.confidence, 'box':list(obj.box), 'mask':polygon})
        detector = pipeline.detector
        scope = product_scope(self.cfg, pipeline.detector, pipeline.second_opinion.names)
        limitations = ['Chưa hiệu chuẩn camera.']
        if scope['unlocalized_examples']:
            limitations.append('Chưa có model nhận riêng: '+', '.join(scope['unlocalized_examples'])+'.')
        if hasattr(pipeline.detector, 'supplemental') and not pipeline.detector.supplemental.ok:
            limitations.append('Model vật bổ sung lỗi hoặc thiếu; không tính các lớp mới là đang hoạt động.')
        selection = getattr(pipeline, 'detector_selection', {})
        if selection.get('fallback'):
            limitations.append('Không dùng được detector GPU đã cấu hình; đang dùng '+selection['file']+'.')
        if view.recording_full:
            limitations.append('Bộ nhớ số liệu đã đầy: tải phiên hiện tại rồi Reset alerts để bắt đầu phiên mới.')
        if not detector.ok:
            limitations.append('Detector không sẵn sàng: '+getattr(detector,'error',''))
        if not people:
            limitations.append('Chưa phát hiện người: đưa người và tay vào khung hình, tăng ánh sáng.')
        if any(row.get('roi_budget_skips',0) for row in out['feature_rows']):
            limitations.append('Thiếu thời gian để dò vật trong vùng nhỏ ở ảnh này; có thể bỏ sót vật ở xa.')
        max_gap = getattr(pipeline, 'cfg', self.cfg)['temporal'].get('max_gap_s',.25)
        if frame_gap > max_gap or out['inference_s'] > max_gap:
            limitations.append(f'Khoảng giữa hai frame {frame_gap*1000:.0f} ms (xử lý {out["inference_s"]*1000:.0f} ms) '
                               f'vượt {max_gap*1000:.0f} ms: lịch sử cảnh báo bị đặt lại nên DANGER không tích lũy được. '
                               'Giảm số người trong khung, đóng ứng dụng nặng, hoặc dùng GPU.')
        return {'runtime_session_id':pipeline.session_id,
                'width':rgb.shape[1], 'height':rgb.shape[0], 'people':people, 'objects':objects,
                'level':out['level'], 'level_name':LEVEL_NAMES[out['level']],
                'green':out['green'], 'observation':out['observation'],
                'caregiver_action':caregiver_action(out['level'], out['observation'], out['green']),
                'reason':reason_vi(out['reason']), 'limitations':limitations,
                'notify':any(p['notify'] for p in people),
                'detector_ok':detector.ok, 'classifier_ok':pipeline.classifier is not None and not pipeline.classifier_error,
                'ms':round(out['inference_s']*1000,1), 'frame_gap_ms':round(frame_gap*1000,1),
                'expired':bool(out.get('expired', False)),
                'max_gap_ms':round(max_gap*1000,1), 'live_model':self.live_name}

    def _alert(self, out, t):
        """Phone alerts and lasting cautions, from the frame (with two cameras: from the louder camera).
        Returns the escalation state and lines for the page's list of current limits."""
        limitations = []
        # A CAUTION that lasts is sent to the phone as urgent (alerts/escalation.py). Notification only:
        # the level shown and written to the session rows stays CAUTION.
        escalation = getattr(self, 'escalation', None)
        if escalation is None:
            escalation = self.escalation = CautionEscalation.from_config(self.cfg)
        escalate = escalation.update(out.get('notify_level', out['level']), out.get('notify_reason', out['reason']), t)
        notifier = getattr(self, 'notifier', None)
        if notifier is not None:
            notifier.frame()
            # Text only: level, reason and time leave this machine, never the image. Uses the
            # frame's overall level, not per person: track IDs change and each new ID would
            # buzz again. notifier.alert adds a quiet time per level.
            # notify_level leaves out someone only eating (food.notify_phone), which stays on screen.
            level, previous = out.get('notify_level', out['level']), getattr(self, 'phone_level', NORMAL)
            self.phone_level = level
            if level > previous and level >= CAUTION:
                reason_text = reason_vi(out.get('notify_reason', out['reason'])) or 'Vật cần chú ý'
                body = f'Trẻ có thể đang cầm vật nguy hiểm ({reason_text})' if level >= DANGER else reason_text
                notifier.alert(level, 'ChildSafe: ' + ('NGUY HIỂM' if level >= DANGER else 'CHÚ Ý'),
                               f"{body} · {time.strftime('%H:%M:%S')}")
            if escalate:
                notifier.alert(DANGER, 'ChildSafe: NGUY HIỂM', escalation_text(
                    escalation.after_s, reason_vi(out.get('notify_reason', out['reason'])), time.strftime('%H:%M:%S')))
            if notifier.status['last_error']:
                limitations.append('Chưa gửi được cảnh báo tới điện thoại ('+notifier.status['last_error']+').')
        hub = getattr(self, 'hardware_hub', None)
        if hub is not None:
            phone_fault = bool(notifier is not None and notifier.status.get('last_error'))
            hw_level = DANGER if escalate else out.get('notify_level', out['level'])
            hub.update(hw_level, out.get('observation', 'unobservable'),
                       out.get('notify_reason', out.get('reason', '')), phone_fault=phone_fault)
            if hub.error:
                limitations.append('Hộp báo động phần cứng chưa kết nối (' + hub.error + ').')
        return escalation, limitations


def create_app(demo: Demo) -> FastAPI:
    app = FastAPI(title="childsafe demo")
    from childsafe.web.play_area import PlayAreaScanner, play_area_router
    app.include_router(play_area_router(PlayAreaScanner(demo.cfg)))
    processing = asyncio.Lock()
    lease = BrowserLease(demo.cfg.get('runtime',{}).get('stale_frame_s',.25), clock=lambda:time.perf_counter())
    session_epoch = None

    @app.post('/api/camera/start')
    async def camera_start(client_t: float, cameras: int = 1):
        nonlocal session_epoch
        if cameras not in (1,2) or (cameras == 2 and getattr(demo,'second',None) is None):
            return JSONResponse({'error':'camera 2 not ready'},status_code=422)
        if processing.locked():
            return JSONResponse({'error':'camera busy'},status_code=503)
        try:
            async with processing:
                result = lease.start(client_t)
                if session_epoch is not None:
                    session_epoch.cancel()
                token = result['token']
                session_epoch = SessionEpoch(lambda:lease.check(token))
                if hasattr(demo,'use_cameras'):
                    lease.stale_s = await run_in_threadpool(demo.use_cameras,cameras)
                await run_in_threadpool(demo.reset)
                demo.session_start_s=time.perf_counter()-getattr(demo,'t0',time.perf_counter())
                demo.session_end_s=None
                result.update(stale_frame_s=lease.stale_s,t=demo.session_start_s,runtime_session_id=getattr(getattr(demo,'pipeline',None),'session_id',None))
            return result
        except FrameRejected as exc:
            return JSONResponse({'error':str(exc)},status_code=409)

    @app.post('/api/camera/second')
    async def camera_second():
        """Before a session with two cameras: loading here keeps it out of the clock exchange of /api/camera/start."""
        if not isinstance(demo,RuntimeDemo):
            return Response(status_code=404)
        return await run_in_threadpool(demo.add_second_camera)

    @app.post('/api/camera/sync')
    async def camera_sync(token: str, client_t: float):
        try:
            return lease.sync(token,client_t)
        except FrameRejected as exc:
            return JSONResponse({'error':str(exc)},status_code=409)

    @app.post('/api/camera/end')
    async def camera_end(token: str):
        try:
            lease.check(token)
            if session_epoch is not None:
                session_epoch.cancel()
            lease.end(token)
            if getattr(demo,'notifier',None) is not None:
                demo.notifier.camera_off()
            demo.session_end_s=time.perf_counter()-getattr(demo,'t0',time.perf_counter())
            return {'ok':True}
        except FrameRejected as exc:
            return JSONResponse({'error':str(exc)},status_code=409)

    @app.post('/api/camera/renew')
    async def camera_renew(token: str, client_t: float):
        if processing.locked():
            return JSONResponse({'error':'camera busy'},status_code=503)
        try:
            return lease.renew(token,client_t)
        except FrameRejected as exc:
            return JSONResponse({'error':str(exc)},status_code=409)

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/terms")
    def terms():
        """Terms of use; the page asks for consent (stored in the browser only) before the camera starts."""
        return FileResponse(STATIC / "terms.html")

    @app.get("/api/info")
    def info():
        return {"models": {n: Path(p).parent.name for n, p in demo.paths.items()}, "corruptions": KINDS,
                'runtime': isinstance(demo, RuntimeDemo), 'live_model':getattr(demo,'live_name',None),
                'stale_frame_s':demo.cfg.get('runtime',{}).get('stale_frame_s',.25),
                # the page keeps the last good result on screen this long through late/expired frames
                'display_hold_s':demo.cfg.get('smoothing',{}).get('lost_hold_s',.8),
                'provenance':getattr(demo,'provenance',{}),
                'detector':getattr(getattr(demo,'pipeline',None),'detector_selection',{}),
                'assessment_scope':'Vật gần vùng miệng trên ảnh; chưa nhận diện nghẹn',
                'product_scope':product_scope(demo.cfg, getattr(getattr(demo,'pipeline',None),'detector',None),
                                                getattr(getattr(getattr(demo,'pipeline',None),'second_opinion',None),'names',())),
                'hazard_policy':demo.cfg.get('hazard_policy',{}),
                'demo_scenes':scenes_for_page(),
                'caution_escalate_s':CautionEscalation.from_config(demo.cfg).after_s,
                'phone_alerts':(dict(demo.notifier.status, url=demo.notifier.url)
                                if getattr(demo,'notifier',None) is not None else None),
                "thresholds": {k: demo.cfg["temporal"][k] for k in ("d_enter", "d_exit")},
                'age_group': demo.cfg.get('age_group', {}),
                'max_people': demo.cfg.get('runtime', {}).get('max_people', 4),
                # YOLO labels the page shows as "đồ ăn" (same list the alert rule uses)
                'any_object_danger': bool(demo.cfg['rules'].get('any_object_danger')),
                'food_labels': demo.cfg.get('food', {}).get('detector_labels', []) if demo.cfg.get('food', {}).get('enabled') else []}

    @app.get("/api/phone")
    async def phone():
        """Pairing dialog status; polling it also syncs with the alert service (throttled)."""
        notifier = getattr(demo, 'notifier', None)
        if notifier is None:
            return JSONResponse({'enabled': False}, headers={'Cache-Control': 'no-store'})
        await run_in_threadpool(notifier.refresh, 1.)
        return JSONResponse({'enabled': True, 'url': notifier.url, 'paired': bool(notifier.pairing_code),
                             'step': getattr(notifier, 'pairing_step', ''), 'link': notifier.pairing_url(),
                             'subscribers': notifier.status['subscribers'], 'sent': notifier.status['sent'],
                             'last_error': notifier.status['last_error']}, headers={'Cache-Control': 'no-store'})

    @app.get("/api/phone/last")
    def phone_last():
        """What the phone did with the newest alert. Local memory only, so the page can ask often."""
        notifier = getattr(demo, 'notifier', None)
        return JSONResponse({'enabled': notifier is not None, 'subscribers': notifier and notifier.status['subscribers'],
                             'alert': notifier and notifier.last_alert()}, headers={'Cache-Control': 'no-store'})

    @app.get("/api/phone/qr.svg")
    def phone_qr():
        notifier = getattr(demo, 'notifier', None)
        link = notifier.pairing_url() if notifier is not None else ''
        if not link:
            return JSONResponse({'error': 'phone alerts not ready'}, status_code=404)
        import segno
        out = io.BytesIO()
        segno.make(link, error='m').save(out, kind='svg', scale=8, border=2, dark='#000', light='#fff')
        return Response(out.getvalue(), media_type='image/svg+xml', headers={'Cache-Control': 'no-store'})

    @app.post('/api/demo/alert')
    def demo_alert(scene: str, escalated: bool = False):
        """Phone copy of a simulated scene (page shortcut). Uses send(), not alert(): the real
        alerts' quiet times and phone_level stay untouched, and nothing enters the session rows."""
        if scene not in SCENES:
            return JSONResponse({'error':'unknown scene'},status_code=422)
        if SCENES[scene]['level'] == NORMAL:
            return {'phone':'safe'}      # a safe scene has nothing to send
        notifier = getattr(demo, 'notifier', None)
        if notifier is None:
            return {'phone':'off'}
        now = time.monotonic()
        if escalated:     # once per key press, after the scene has lasted: never throttled
            if not SCENES[scene]['level'] == CAUTION:
                return JSONResponse({'error':'only a caution scene escalates'},status_code=422)
            demo.demo_phone_t = now
            notifier.send(*phone_message(scene, time.strftime('%H:%M:%S'),
                                         CautionEscalation.from_config(demo.cfg).after_s))
            return {'phone':'urgent'}
        last = getattr(demo, 'demo_phone_t', None)
        if last is not None and now-last < PHONE_MIN_GAP_S:
            return {'phone':'throttled','retry_s':round(PHONE_MIN_GAP_S-(now-last),1)}
        demo.demo_phone_t = now
        notifier.send(*phone_message(scene, time.strftime('%H:%M:%S')))
        return {'phone':'queued'}

    @app.post("/api/frame")
    async def frame(request: Request, kind: str = "", severity: int = 0, mode: str = "hand",
                    token: str = '', sequence: int = -1, capture_t: float = float('nan'),
                    first: int = 0, pair_gap: float = .05):
        # first: with two cameras, how many bytes of the body are camera 1's image; camera 2's follows.
        # pair_gap: seconds between the two images, .05 (the most the distance check accepts) when unknown.
        # Inference must not block the event loop (/info/reset can remain responsive).
        # Reject overlap rather than queuing old images behind the current frame.
        if processing.locked():
            return JSONResponse({'error': 'frame processing busy; retry with a fresh frame'},
                                status_code=503, headers={'Retry-After': '1'})
        async with processing:
            body = bytearray()
            async for chunk in request.stream():
                body.extend(chunk)
                if len(body) > 8*1024*1024:
                    return JSONResponse({'error':'frame exceeds 8 MB limit'},status_code=413)
            body = bytes(body)
            if not isinstance(demo,RuntimeDemo):
                return JSONResponse(await run_in_threadpool(demo.frame, body, kind, severity, mode))
            try:
                if first and (demo.second is None or not 0 < first < len(body)):
                    return JSONResponse({'error':'camera 2 not ready or image sizes wrong'},status_code=422)
                deadline, age = lease.frame(token,sequence,capture_t)
                timing = dict(deadline=deadline,frame_age_s=age,sequence=sequence,capture_t=capture_t,
                              clock_uncertainty_s=lease.uncertainty,session_epoch=session_epoch)
                if first:
                    result = await run_in_threadpool(functools.partial(
                        demo.frame_pair, (body[:first],body[first:]), kind, severity,
                        gap_s=pair_gap if pair_gap >= 0 else 1., **timing))      # NaN too: not the same moment
                else:
                    result = await run_in_threadpool(functools.partial(demo.frame, body, kind, severity, mode, **timing))
                lease.check(token)  # Stop/expiry while inference ran discards the reply.
                result['clock_uncertainty_s'] = lease.uncertainty
                result['age_scope'] = 'browser snapshot to server; not camera sensor latency'
                return JSONResponse(result)
            except FrameRejected as exc:
                return JSONResponse({'error':str(exc)},status_code=409)
            except (UnidentifiedImageError,ValueError,OSError):
                return JSONResponse({'error':'invalid image or image exceeds pixel limit'},status_code=422)

    @app.post("/api/reset")
    async def reset(token: str = ''):
        if processing.locked():
            return JSONResponse({'error':'camera busy; retry reset'},status_code=503)
        if isinstance(demo,RuntimeDemo):
            try:
                lease.check(token)
                lease.reset_floor = lease.clock()
            except FrameRejected as exc:
                return JSONResponse({'error':str(exc)},status_code=409)
        with demo.lock:
            demo.reset()
            if isinstance(demo,RuntimeDemo):
                demo.session_start_s=time.perf_counter()-demo.t0
                demo.session_end_s=None
        return {"ok": True}

    @app.get('/api/session.csv')
    def session_csv(camera: int = 1):
        """Camera 2's rows are a file of their own: the metrics are defined for one camera's session."""
        if not isinstance(demo, RuntimeDemo) or camera not in (1,2) or (camera == 2 and demo.second is None):
            return Response(status_code=404)
        name = 'camera_session.csv' if camera == 1 else 'camera2_session.csv'
        return Response(demo.session_csv(camera), media_type='text/csv',
                        headers={'Content-Disposition':f'attachment; filename="{name}"'})

    @app.post('/api/annotation')
    async def annotation(token: str, action: str, label: str='uncertain'):
        if not isinstance(demo,RuntimeDemo):
            return Response(status_code=404)
        try:
            lease.check(token)
            if action not in ('start','end') or label not in ('unsafe_mouthing','non_event','uncertain'):
                raise FrameRejected('invalid annotation action/label')
            now=time.perf_counter()-demo.t0
            if action=='start':
                if demo.open_annotation is not None:
                    raise FrameRejected('finish the current annotation first')
                demo.open_annotation={'start':now,'label':label,'session_id':demo.pipeline.session_id}
            else:
                if demo.open_annotation is None:
                    raise FrameRejected('no open annotation')
                if len(demo.annotations)>=10000:
                    raise FrameRejected('annotation capacity reached; export and reset')
                demo.annotations.append(dict(demo.open_annotation,end=now))
                demo.open_annotation=None
            return {'t':now,'action':action,'scope':'observer click received by server; annotation delay not measured'}
        except FrameRejected as exc:
            return JSONResponse({'error':str(exc)},status_code=409)

    @app.get('/api/annotations.csv')
    async def annotations():
        if not isinstance(demo,RuntimeDemo):
            return Response(status_code=404)
        import pandas as pd
        return Response(pd.DataFrame(demo.annotations,columns=['start','end','label','session_id']).to_csv(index=False),
                        media_type='text/csv',headers={'Content-Disposition':'attachment; filename="annotations.csv"'})

    @app.get('/api/session.json')
    async def session_metadata():
        if not isinstance(demo,RuntimeDemo):
            return Response(status_code=404)
        return {'provenance':getattr(demo,'provenance',{}),'start_s':getattr(demo,'session_start_s',None),
                'end_s':getattr(demo,'session_end_s',None),'cameras':getattr(demo,'cameras',1),'runtime_session_id':demo.pipeline.session_id,
                'unfinished_annotation':getattr(demo,'open_annotation',None) is not None,
                'annotation_clock':'observer click arrival on server; human reaction delay not measured',
                'scope':'numerical metadata only; no sensor capture timestamp or medical diagnosis'}

    return app
