"""Local segmentation, temporary IDs and per-person landmark/alert histories."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import dataclass, field, replace
import math
from pathlib import Path
import threading
import time

import cv2
import numpy as np

from childsafe.alerts.hazards import pick_object
from childsafe.alerts.processor import NORMAL, AlertProcessor
from childsafe.classifier.fusion import describe
from childsafe.vision.age_group import ADULT, AgeGroupEstimator
from childsafe.vision.detection import SegmentationDetector
from childsafe.vision.tracking import PersonTracker, associate_object, iou, resolve_hands
from childsafe.vision.elevated import ElevatedQuality, light, object_proximity
from childsafe.vision.many_names import ManyNames
from childsafe.vision.names import SteadyNames
from childsafe.vision.objects import (MaskEvidence, assign_objects, object_at_mouth, same_object as _same_object,
                                     sharp_without_hand)
from childsafe.vision.people import EarlyLook, FaceSearch, detect_person, one_face_each
from childsafe.runtime.contracts import PersonState

OBJ_COLUMNS = ['p_unsafe_raw','p_unsafe_cal','obj_class','obj_conf','p_unknown_cal']


@dataclass
class SceneLandmarks:
    people: dict = field(default_factory=dict)
    boxes: dict = field(default_factory=dict)
    objects: list = field(default_factory=list)


def _once(function, *args):
    """A call that is worked out the first time it is asked for, from any thread, and remembered."""
    lock, kept = threading.Lock(), []
    def answer():
        with lock:
            if not kept:
                kept.append(function(*args))
        return kept[0]
    return answer


class FramePipeline:
    def __init__(self, cfg, ckpt, components=None, classify_all=False, classify_input='hand_crop',
                 detector=None, landmark_factory=None, classifier=None):
        self.cfg, self.components = cfg, components
        from childsafe.evaluation.sessions import config_hash,file_hash,code_hash
        from childsafe.vision.detection import (select_weights, describe_selection, detector_hash, smaller_if_slow,
                                                SupplementalDetector)
        weights = select_weights(cfg.get('detector', {}))
        self.detector_selection = describe_selection(cfg.get('detector', {}))
        self.provenance = dict(config_sha256=config_hash(cfg),code_sha256=code_hash(),
                               classifier_sha256=file_hash(ckpt) if ckpt and Path(ckpt).is_file() else None,
                               detector_sha256=detector_hash(cfg.get('detector', {})))
        dc = cfg.get('detector', {})
        make = lambda path: SegmentationDetector(
            path, dc.get('min_conf', .5),
            object_confidence=dc.get('object_min_conf'), device=dc.get('device', 'auto'),
            imgsz=dc.get('imgsz', 640), cpu_threads=cfg.get('runtime', {}).get('cpu_threads', 0))
        self.detector = detector if detector is not None else smaller_if_slow(make(weights), dc, make)
        self._make_detector, self._lighter, self._late = (make if detector is None else None), None, deque(maxlen=60)
        if detector is None and self.detector.weights_file != Path(weights).name:
            self.detector_selection.update(file=self.detector.weights_file, selection_reason='larger_weights_too_slow_here')
        if detector is None and dc.get('supplemental_weights'):
            if not dc.get('roi_zoom', False) or dc.get('roi_budget_per_frame', 1) < 1:
                raise ValueError('supplemental detector requires enabled ROI detection and a positive ROI budget')
            supplemental = SegmentationDetector(dc['supplemental_weights'],
                dc.get('supplemental_min_conf', .5), device=dc.get('device', 'auto'),
                imgsz=dc.get('imgsz', 640), cpu_threads=cfg.get('runtime', {}).get('cpu_threads', 0))
            self.detector = SupplementalDetector(self.detector, supplemental, self.provenance['detector_sha256'])
            self.detector_selection['supplemental'] = dict(file=supplemental.weights_file,
                ready=supplemental.ok, classes=supplemental.names, sha256=supplemental.checksum)
        self.missed_objects = None
        file = (dc.get('open_names') or {}).get('file')
        if (detector is None and file and dc['open_names'].get('enabled') and Path(file).is_file()
                and str(getattr(self.detector, 'device', 'cpu')) not in ('cpu', 'intel')):       # too slow for a processor
            from childsafe.vision.open_names import MissedObjects, OpenNameDetector
            extra = OpenNameDetector(file)
            if extra.ok:
                self.missed_objects = MissedObjects(extra.speed_up(), cfg)
                self.detector_selection['open_names'] = dict(file=Path(file).name, sha256=extra.checksum)
        if detector is None:
            self.detector_selection['device'] = str(self.detector.device)   # the engine really in use
        if getattr(self.detector, 'checksum', ''):
            self.provenance['detector_sha256'] = self.detector.checksum
        if detector is not None and getattr(detector, 'weights_file', None):
            self.detector_selection.update(file=detector.weights_file,
                                           device=str(getattr(detector, 'device', 'unknown')),
                                           fallback=False, selection_reason='explicit_detector')
        real_landmarks = landmark_factory is None
        if landmark_factory is None:
            def landmark_factory():
                from childsafe.vision.landmarks import LandmarkDetector
                lc = cfg['landmarks']
                return LandmarkDetector(cfg['paths']['face_model'], cfg['paths']['hand_model'],
                                        lc['num_hands'], lc['min_face_conf'], lc['min_hand_conf'])
        self.landmark_factory = landmark_factory
        self.classifier, self.classifier_error = classifier, ''
        if classifier is None and ckpt:
            try:
                from childsafe.classifier.memory import with_memory
                from childsafe.vision.object_classifier import ObjectClassifier
                self.classifier = with_memory(ObjectClassifier(ckpt), cfg)
            except Exception as exc:
                self.classifier_error = type(exc).__name__
        # Weak YOLO boxes are used only with the classifier's agreement (vision/second_opinion.py).
        from childsafe.vision.second_opinion import SecondOpinion
        first = getattr(self.detector, 'primary', self.detector)
        self.second_opinion = SecondOpinion(self.classifier, cfg, getattr(first, 'weights_file', ''))
        self.steady_names = SteadyNames(cfg)
        self.many_names = self.second_opinion.many_names = ManyNames(self.classifier, cfg, getattr(first, 'weights_file', ''))
        from childsafe.vision.mouth_net import MouthNet
        self.mouth_net = MouthNet(cfg)
        if self.second_opinion.ready and isinstance(first, SegmentationDetector):
            first.lower = self.second_opinion.lower
        if getattr(self.classifier, 'memory_sha256', None):
            self.provenance['object_memory_sha256'] = self.classifier.memory_sha256
        self.tracker = PersonTracker(max_people=cfg.get('runtime', {}).get('max_people', 4),
                                     hold_s=cfg.get('runtime', {}).get('identity_hold_s', 3.),
                                     primary_only=cfg.get('runtime', {}).get('primary_person_only', False))
        self.states: dict[int,PersonState] = {}
        self.session_id = 0
        self.geometry_inputs = {}
        # Creating a MediaPipe face+hand landmarker costs ~0.4 s. Ambiguous (overlapping) people get a
        # new temporary ID on every frame, so creating one per ID stalled the loop to >1 s per frame
        # and the 0.25 s continuity rule then reset all alert history. Instances are pooled instead:
        # only people tracked in this frame hold one, and released instances are reused.
        self._landmark_pool = []
        if real_landmarks:
            self.warm_up(cfg.get('runtime', {}).get('prewarm_people', 2))

    def change_detector_when_late(self):
        """For live use: keep the smaller detector ready and change to it when the one in use makes too many frames late.
        Recorded sessions keep one detector throughout."""
        dc = self.cfg.get('detector', {})
        fast = dc.get('weights_gpu_fast')
        if (self._make_detector and dc.get('gpu_max_ms') and fast and Path(fast).is_file()
                and isinstance(self.detector, SegmentationDetector)
                and self.detector.weights_file == Path(dc.get('weights_gpu') or '').name != Path(fast).name):
            lighter = self._make_detector(fast)
            if lighter.ok:
                lighter.detect(np.zeros((720, 1280, 3), np.uint8))
                self._lighter = lighter

    def _lighten(self, late):
        """More than a third of the last 60 frames came too late to be used: a smaller detector sees more than none."""
        self._late.append(late)
        if self._lighter is None or len(self._late) < self._late.maxlen or sum(self._late) * 3 <= len(self._late):
            return
        lower, self.detector, self._lighter = self.detector.lower, self._lighter, None
        self.detector.lower = lower
        self.second_opinion.use_detector(self.detector.weights_file)
        self.detector_selection.update(file=self.detector.weights_file, selection_reason='larger_weights_made_frames_late')
        self.provenance['detector_sha256'] = self.detector.checksum

    def warm_up(self, people=2):
        """Load models and run each once now. Otherwise the first person to walk in froze the loop: 5.6 s
        in a test pinned to four efficiency cores, and every further new person 0.15-0.3 s."""
        try:
            while len(self._landmark_pool) < min(people, self.tracker.max_people):
                self._landmark_pool.append(self.landmark_factory())
        except Exception:
            pass                         # reported per person by _acquire_landmarks, as before
        blank = np.zeros((720, 1280, 3), np.uint8)
        for lm in self._landmark_pool:
            lm.detect(blank, 0.)
        if isinstance(self.detector, SegmentationDetector):
            self.detector.detect(blank)
            self.detector.detect(blank[:640, :640])      # the square zoom crop has its own first-run cost
            if getattr(self, 'missed_objects', None) is not None:
                self.missed_objects(blank[:640, :640].copy(), [])
        if self.classifier is not None and not self.classifier_error:
            try:
                getattr(self.classifier, 'speed_up', lambda: None)()
                self.classifier(blank, (0, 0, 224, 224))
            except Exception:
                pass                     # a failing classifier is reported on its first real crop
        if getattr(self, 'mouth_net', None) is not None:
            self.mouth_net.warm_up()

    def _new_state(self) -> PersonState:
        from childsafe.vision.geometry import GeometryExtractor
        return dict(processor=AlertProcessor(self.cfg, self.components), geometry=GeometryExtractor(),
                    landmarks=None, landmark_failed=False, error='', classifier_error='', features={}, object_box=None,
                    quality=ElevatedQuality(self.cfg.get('quality', {})),
                    mask_evidence=MaskEvidence(self.cfg.get('quality',{}),self.cfg['temporal']['max_gap_s'],
                                               self.steady_names.may_rename),
                    age=AgeGroupEstimator(self.cfg.get('age_group', {})), face_search=FaceSearch())

    def _apply_age(self, out, state):
        """Do not raise alerts for a person judged an adult (age_group.enabled and ignore_adults).
        The processor keeps its history, so a later 'child' or 'unknown' reading alerts as before.
        'unknown' and 'child' are never suppressed."""
        ac = self.cfg.get('age_group', {})
        group = state['age'].group
        ignored = bool(ac.get('enabled', False) and ac.get('ignore_adults', True) and group == ADULT)
        out.update(age_group=group, ignored_adult=ignored)
        if ignored:
            out.update(raw_level=out['level'], level=NORMAL, reason='adult; alerts not raised')
        return out

    @staticmethod
    def _clear_classification(state):
        for cache in ('classified', 'classified_hand', 'obj_result'):
            state.pop(cache, None)
        state['processor'].obj = None

    def _acquire_landmarks(self, state):
        if state['landmarks'] is not None or state['landmark_failed']:
            return
        try:
            state['landmarks'] = self._landmark_pool.pop() if self._landmark_pool else self.landmark_factory()
        except Exception as exc:
            state['error'] = type(exc).__name__
            state['landmark_failed'] = True   # do not retry a failing factory on every frame

    def _release_landmarks(self, state):
        lm, state['landmarks'] = state['landmarks'], None
        if lm is None:
            return
        if len(self._landmark_pool) < self.tracker.max_people:
            self._landmark_pool.append(lm)
        else:
            lm.close()

    def _zoom_detect(self, rgb, scene, active, ambiguous, deadline=None):
        """Second detector pass on a crop around each person's hands and mouth. The full frame is
        resized to imgsz (640), so a small or distant held object is only a few pixels wide; in the
        crop it is several times larger. Objects found there are mapped back to full-frame
        coordinates (mask included) and merged with the full-frame detections (higher score wins
        when they overlap). Only for the real detector (fakes in tests do not declare support)."""
        dc = self.cfg.get('detector', {})
        if not dc.get('roi_zoom', False) or not getattr(self.detector, 'supports_roi', False):
            return 0
        h, w = rgb.shape[:2]
        found = 0
        budget=dc.get('roi_budget_per_frame',self.tracker.max_people)
        if not isinstance(budget,int) or isinstance(budget,bool) or budget<0:
            raise ValueError('roi_budget_per_frame must be a nonnegative integer')
        cursor=getattr(self,'_roi_cursor',0)%max(len(active),1)
        ordered=active[cursor:]+active[:cursor]
        self._roi_cursor=(cursor+1)%max(len(active),1)
        for track in ordered:
            if self.roi_passes>=budget or (deadline is not None and time.perf_counter()>=deadline):
                break
            lm = scene.people.get(track.person_id)
            if track.person_id in ambiguous or lm is None:
                continue
            # No hand found: a fist around an object at the mouth often hides the hand, which is
            # exactly when the small object needs the zoomed pass. Crop around the mouth instead.
            mouth_only = not lm.hands
            upper_body_fallback = False
            if mouth_only and (lm.face is None or not dc.get('roi_mouth_without_hand', True)):
                if dc.get('roi_upper_body_fallback', False):
                    upper_body_fallback = True
                else:
                    continue
            # A full-frame mask already resolves the held object: do not repeat
            # segmentation just to obtain a second view of the same visible pixels.
            if dc.get('roi_skip_resolved', True) and not hasattr(self.detector, 'supplemental'):
                resolved = False
                for detection in scene.objects:
                    if detection.mask is None or detection.confidence < self.cfg.get('quality', {}).get('min_mask_conf', .6):
                        continue
                    owner, unclear = associate_object(detection, active, scene.people,
                        max_distance_ratio=self.cfg.get('quality',{}).get('max_hand_object_ratio',1.5))
                    if owner == track.person_id and not unclear:
                        if lm.face is None:
                            continue
                        from childsafe.vision.geometry import face_measures
                        features = dict(face_width=face_measures(lm.face)['face_width'], hand_ok=True,
                                        mouth_visible=True, association_ambiguous=False, quality_reasons=[])
                        proximity = object_proximity(detection, lm, features, self.cfg.get('quality', {}))
                        if proximity['proximity_evidence'] and proximity['object_d_relative'] < self.cfg['temporal']['d_exit']:
                            resolved = True
                            break
                if resolved:
                    continue
            hands=lm.hands
            if dc.get('roi_per_hand',True) and len(hands)>1:
                cursors=getattr(self,'_roi_hand_cursors',{})
                cursors={pid:value for pid,value in cursors.items() if pid in {p.person_id for p in active}}
                order=list(range(len(hands)))
                if lm.face is not None:
                    mouth=lm.face[[13,14,78,308],:2].mean(0)
                    order.sort(key=lambda i:float(np.linalg.norm(hands[i][:,:2]-mouth,axis=1).min()))
                cursor=cursors.get(track.person_id,0)
                hands=[hands[order[cursor%len(order)]]]
                cursors[track.person_id]=cursor+1; self._roi_hand_cursors=cursors
            if upper_body_fallback:
                px0, py0, px1, py1 = track.box
                pw, ph = max(1., px1 - px0), max(1., py1 - py0)
                cx, cy = 0.5 * (px0 + px1), py0 + 0.32 * ph
                side = max(pw, 0.60 * ph) * dc.get('roi_upper_body_scale', 1.15)
            elif mouth_only:
                from childsafe.vision.geometry import face_measures
                fm = face_measures(lm.face)
                (cx, cy), side = fm['mouth'], fm['face_width'] * dc.get('roi_mouth_scale', 2.5)
            else:
                pts = [hd[:, :2] for hd in hands]
                if lm.face is not None:
                    pts.append(lm.face[[13, 14, 78, 308], :2])
                pts = np.concatenate(pts)
                (x0, y0), (x1, y1) = pts.min(0), pts.max(0)
                side = max(x1 - x0, y1 - y0) * dc.get('roi_scale', 1.8)
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
            side = min(max(side, dc.get('roi_min_px', 192)), min(h, w))
            if side * side > dc.get('roi_max_frame_frac', .5) * h * w:
                continue   # crop would be most of the frame: nothing to gain
            bx0 = int(min(max(cx - side / 2, 0), w - side)); by0 = int(min(max(cy - side / 2, 0), h - side))
            bx1, by1 = int(bx0 + side), int(by0 + side)
            full_cost=getattr(self,'timings',{}).get('detector_s',0.)
            boot_cost=full_cost*1.2*(2 if hasattr(self.detector,'supplemental') else 1)
            estimated=max(dc.get('roi_min_budget_s',.06),getattr(self,'_roi_cost_s',boot_cost))
            if deadline is not None and deadline-time.perf_counter()<estimated+.01:
                self.roi_budget_skips=getattr(self,'roi_budget_skips',0)+1
                continue
            self.roi_passes+=1
            detect_roi = getattr(self.detector, 'detect_roi', self.detector.detect)
            roi_start=time.perf_counter()
            crop = np.ascontiguousarray(rgb[by0:by1, bx0:bx1])
            roi_detections=self._timed('detector_s',detect_roi,crop)
            if getattr(self, 'missed_objects', None) is not None:
                roi_detections = roi_detections + self._timed('detector_s', self.missed_objects, crop, roi_detections)
            cost=time.perf_counter()-roi_start
            self._roi_cost_s=.8*getattr(self,'_roi_cost_s',cost)+.2*cost
            for d in roi_detections:
                if d.label == 'person':
                    continue
                box = (d.box[0] + bx0, d.box[1] + by0, d.box[2] + bx0, d.box[3] + by0)
                mask = None
                if d.mask is not None:
                    mask = np.zeros((h, w), bool)
                    mask[by0:by0 + d.mask.shape[0], bx0:bx0 + d.mask.shape[1]] = d.mask
                obj = replace(d, box=box, mask=mask)
                same = [k for k, o in enumerate(scene.objects) if iou(o.box, box) > .5]
                if same and (obj.source == 'open names' or obj.source != 'supplemental' and all(
                        scene.objects[k].confidence >= obj.confidence for k in same)):
                    continue
                scene.objects = [o for k, o in enumerate(scene.objects) if k not in same] + [obj]
                found += 1
        return found

    def _look_again(self, rgb, scene, deadline):
        """The objects after the classifier's second look; YOLO's own confident ones if it fails."""
        try:
            spare = None if deadline is None else deadline - self.cfg.get('cascade', {}).get('classify_min_budget_s', .04)
            return self.second_opinion(rgb, scene.objects, scene.people, spare, time.perf_counter)
        except Exception as exc:
            self.classifier_error = type(exc).__name__
            return [d for d in scene.objects if d.confidence >= self.second_opinion.weak]

    def _confident_unsafe(self, result):
        rc = self.cfg.get('rules', {})
        return (result.get('p_unsafe_cal', 0) >= rc.get('hand_crop_min_p_unsafe', .8)
                and result.get('obj_conf', 0) >= self.cfg['calibration']['reject_threshold']
                and result.get('obj_class') not in ('other', 'unknown', 'empty_hand')
                and result.get('p_unknown_cal', 0) < .5)

    def _hand_crop_fallback(self, state, rgb, f, t):
        """YOLO (COCO classes) often misses the small object held at the mouth, and then nothing
        was classified at all. As in the original Module B design, classify the area around the hand
        instead. Classification describes the crop; without a localized reliable
        object mask this is suspicion only, never confirmed proximity evidence."""
        rc = self.cfg.get('rules', {})
        if (not rc.get('hand_crop_fallback', False) or self.classifier is None
                or not f.get('mouth_visible') or not f.get('detector_ok', True)):
            return None
        from childsafe.vision.object_classifier import hand_crop_box
        h, w = rgb.shape[:2]
        box = hand_crop_box(f, w, h, self.cfg['cascade']['crop_scale'])
        if box is None:
            return None
        last = state.get('classified_hand')
        if last is not None and 0 <= t-last[0] < self.cfg.get('cascade', {}).get('classify_interval_s', .1):
            result = last[1]
        else:
            try:
                result = self._timed('classifier_s',self.classifier,rgb,box)
                self.classifier_error = ''
                state['classifier_error'] = ''
            except Exception as exc:
                self.classifier_error = type(exc).__name__
                state['classifier_error'] = self.classifier_error
                self._clear_classification(state)
                return None
            state['classified_hand'] = (t, result)
        if not result:
            return None
        f.update(evidence_source='hand_crop',classification_source='hand_crop',distance_source='hand')
        return result

    def reset(self, session_id=None):
        for state in self.states.values():
            self._release_landmarks(state)
        self.states.clear()
        self.tracker.reset()
        self.steady_names.reset()
        self.many_names.reset()
        self._roi_hand_cursors={}; self._hand_retry_cursor=0
        self.session_id = self.session_id + 1 if session_id is None else session_id

    def _timed(self, stage, function, *args, **kwargs):
        if stage=='detector_s':
            count = 2 if getattr(function, '__name__', '') == 'detect_roi' else 1
            self.detector_calls=getattr(self,'detector_calls',0)+count
        start = time.perf_counter()
        try:
            return function(*args, **kwargs)
        finally:
            if not hasattr(self,'timings'):
                self.timings = {}
            elapsed=time.perf_counter()-start
            self.timings[stage] = self.timings.get(stage,0.) + elapsed
            if stage=='classifier_s':
                self._classifier_cost_s=.8*getattr(self,'_classifier_cost_s',elapsed)+.2*elapsed

    def _find_landmarks(self, rgb, people, scene, early={}):
        """Face and hands of everyone side by side: each person has their own models, and the points are the same.
        Two people took 65 ms instead of 120 on the demo laptop. One person's failure leaves the others."""
        if len(people) == 1:
            answers = [lambda: detect_person(people[0][1]['landmarks'], rgb, *people[0][2],
                                             early=early.get(people[0][0]), search=people[0][1]['face_search'])]
        else:
            answers = [self._workers().submit(detect_person, state['landmarks'], rgb, *given, early=early.get(pid),
                                              search=state['face_search']).result for pid, state, given in people]
        for (pid, state, _), answer in zip(people, answers):
            try:
                scene.people[pid] = answer()
                state['error'] = ''
            except Exception as exc:
                state['error'] = type(exc).__name__
        for pid in one_face_each(scene.people, scene.boxes):       # someone else's face: do not follow it
            self.states[pid]['face_search'] = FaceSearch()

    def _workers(self):
        if getattr(self, '_people_workers', None) is None:
            self._people_workers = ThreadPoolExecutor(max(2, self.tracker.max_people), 'childsafe-people')
        return self._people_workers

    def _start_early(self, rgb, t):
        """Look for the face and hands of everyone in the last two pictures while the object detector is still busy
        with this one (vision/people.py EarlyLook)."""
        early = {}
        for pid, state in self.states.items():
            box, lone, times, when = state.get('looked') or (None, False, 0, t)
            if times > 1 and t-when <= self.cfg['temporal']['max_gap_s'] and state['landmarks'] is not None:
                early[pid] = EarlyLook(self._workers().submit, state['landmarks'], rgb, box, lone, t,
                                       self.cfg.get('landmarks', {}), state['face_search'])
        return early

    def process(self, rgb, t, *, received_t=None, frame_age_s=0., frame_valid=True, source_ok=True,
                processing_deadline=None):
        start = time.perf_counter()
        self.timings = {}
        self.detector_calls,self.roi_passes,self.roi_budget_skips=0,0,0
        self.geometry_inputs = {}
        import copy
        prior_processors = ({pid:copy.deepcopy(state['processor']) for pid,state in self.states.items()}
                            if processing_deadline is not None else {})
        h, w = rgb.shape[:2]
        rt = self.cfg.get('runtime', {})
        stale_s = rt.get('stale_frame_s', .25)
        valid = frame_valid and frame_age_s <= stale_s
        valid = valid and (processing_deadline is None or start <= processing_deadline)
        # Extra looks stop here, so that frames stay quick; a frame is thrown away only after processing_deadline.
        extra_deadline = (None if processing_deadline is None else
                          processing_deadline-max(0., stale_s-rt.get('extra_work_s', stale_s)))
        scene = SceneLandmarks()
        early = self._start_early(rgb, t) if valid and source_ok else {}
        whole = _once(light, rgb)              # the light in the whole picture, for everyone whose face is not seen
        if any(not state['features'].get('face_ok') for state in self.states.values()):
            self._workers().submit(whole)
        try:
            detections = self._timed('detector_s',self.detector.detect,rgb) if valid and source_ok else []
        finally:
            if early:                          # each person's models look at one picture at a time
                self._timed('landmarks_s', wait, [e.answer for e in early.values()])
        active, retired = self.tracker.update(detections, t) if valid and source_ok else ([], set())
        retry_pid=None
        if active:
            retry_index=getattr(self,'_hand_retry_cursor',0)%len(active)
            retry_pid=active[retry_index].person_id
            self._hand_retry_cursor=(retry_index+1)%len(active)
        active_now = {track.person_id for track in active}
        for pid, state in self.states.items():   # release first, so new IDs reuse these instances
            if pid not in active_now:
                self._release_landmarks(state)
        visible=[]
        for track in active:
            pid = track.person_id
            if pid not in self.states:
                self.states[pid] = self._new_state()
            state = self.states[pid]
            if track.history_reset:
                state['processor'].reset()
                self._clear_classification(state)
                state['geometry'].__init__()
                state['quality'] = ElevatedQuality(self.cfg.get('quality', {}))
                state['mask_evidence'].reset()
                state['object_box'] = None
                state['face_search'] = FaceSearch()
                state['age'].reset()
            if processing_deadline is None or time.perf_counter()<processing_deadline:
                self._acquire_landmarks(state)
            box = tuple(int(v) for v in track.box)
            box = (max(0,box[0]), max(0,box[1]), min(w,box[2]), min(h,box[3]))
            scene.boxes[pid] = box
            if (state['landmarks'] is not None and box[2] > box[0] and box[3] > box[1]
                    and (processing_deadline is None or time.perf_counter()<processing_deadline)):
                landmark_cfg=dict(self.cfg.get('landmarks',{}))
                landmark_cfg['hand_roi_retry']=bool(landmark_cfg.get('hand_roi_retry',False)
                    and pid==retry_pid and not track.ambiguous)
                visible.append((pid,state,(box,t,landmark_cfg,len(active)==1 and not track.ambiguous,extra_deadline)))
        if visible:
            self._timed('landmarks_s',self._find_landmarks,rgb,visible,scene,early)
        looked = {pid: (given[0], given[3]) for pid, _, given in visible}
        for pid, state in self.states.items():
            state['looked'] = (*looked[pid], (state.get('looked') or (0, 0, 0))[2] + 1, t) if pid in looked else None
        ambiguous = {p.person_id for p in active if p.ambiguous}
        # Whose hand is whose: duplicates across crops go to the person whose mouth they are
        # clearly closer to; only truly unclear hands make people ambiguous (see resolve_hands).
        ambiguous |= resolve_hands(scene.people, scene.boxes)
        scene.objects = [d for d in detections if d.label != 'person']
        rules, qc = self.cfg.get('rules', {}), self.cfg.get('quality', {})
        decides = qc.get('mouth_decides_owner', False)
        unknown = {p.person_id for p in active if p.ambiguous} if decides else ambiguous      # who is who, not whose hand
        roi_found = self._zoom_detect(rgb, scene, active, unknown,extra_deadline) if valid and source_ok else 0
        self.second_opinion.answers, self.second_opinion.readings = {}, {}
        if scene.objects and self.second_opinion.ready:
            scene.objects = self._timed('second_opinion_s', self._look_again, rgb, scene, extra_deadline)
        seen_names = ';'.join(f'{d.label}:{d.confidence:.2f}' for d in scene.objects)      # as YOLO said, for the log
        scene.objects = self.many_names(self.steady_names(scene.objects, t), self.second_opinion.readings, t)
        claim = lambda objects: object_at_mouth(objects, active, scene.people, qc.get('mouth_claim_face_widths', .35),
                                                qc.get('mouth_claim_max_size_face_widths', 2.5),
                                                small_face_widths=qc.get('mouth_claim_small_face_widths', 0.)
                                                ) if qc.get('mouth_claim', True) else {}
        at_mouth = {id(d): pid for pid, objs in claim(scene.objects).items() for d in objs} if decides else {}
        assignments=assign_objects(scene.objects,active,scene.people,qc.get('max_hand_object_ratio',1.5), at_mouth,
                                   set(rules.get('held_sharp_labels', [])) | set(rules.get('held_caution_labels', []))
                                   if decides else None)
        assigned=assignments.owned
        ambiguous.update(assignments.ambiguous)
        # Whose hand it is matters less than whose mouth the object is at: that person can be judged by the object.
        ambiguous -= {pid for pid, objs in assigned.items() if any(at_mouth.get(id(d)) == pid for d in objs)}
        # No hand found (a fist hides it): a confident knife/scissors mostly inside one person's box
        # is still that person's held object, for classification and the held-sharp rule.
        claimed = {id(d) for objs in assigned.values() for d in objs}
        for pid, objs in sharp_without_hand([d for d in scene.objects if id(d) not in claimed], active,
                                            scene.people, set(rules.get('held_sharp_labels', [])),
                                            rules.get('held_sharp_min_conf', .6)).items():
            if pid not in ambiguous:
                assigned[pid].extend(objs)
        # Still unclaimed but touching one person's mouth (hand lost, or nothing in the hands):
        # that person's object (quality.mouth_claim_*). Evidence gates still apply downstream.
        mouth_ids = set()
        claimed = {id(d) for objs in assigned.values() for d in objs}
        for pid, objs in claim([d for d in scene.objects if id(d) not in claimed]).items():
            if pid not in ambiguous or decides:             # with `decides`, unclear hands do not hide it either
                assigned[pid].extend(objs)
                mouth_ids.update(id(d) for d in objs)
                ambiguous.discard(pid)
        outputs, rows = [], []
        active_ids = {p.person_id for p in active}
        for track in active:
            pid, state = track.person_id, self.states[track.person_id]
            lm = scene.people.get(pid)
            f = state['geometry'](lm) if lm is not None else dict(t=t, face_ok=0, hand_ok=0)
            f.update(schema_version=2, person_id=pid, session_id=self.session_id,
                     history_reset=track.history_reset, person_reset=track.history_reset,
                     source_ok=source_ok, frame_valid=valid, received_t=received_t if received_t is not None else t,
                     frame_age_s=frame_age_s, detector_ok=self.detector.ok,
                     classifier_ok=self.classifier is not None and not state['classifier_error'],
                     mouth_visible=lm is not None and lm.face is not None,
                     association_ambiguous=pid in ambiguous, calibrated=self.cfg.get('quality', {}).get('calibrated', False),
                     object_coverage=self.cfg.get('detector', {}).get('complete_object_coverage', False),
                     quality_reasons=[state['error']] if state['error'] else [],
                     # every non-person detection in the frame, assigned or not (diagnostics only)
                     person_x0=float(track.box[0]), person_y0=float(track.box[1]),
                     person_x1=float(track.box[2]), person_y1=float(track.box[3]),
                     yolo_people=sum(d.label == 'person' for d in detections), tracked=True,
                     scene_objects=len(scene.objects), roi_objects=roi_found,
                     scene_object_labels=seen_names,
                     assigned_objects=len(assigned[pid]))
            f.update(hand_roi_attempted=bool(getattr(lm,'hand_roi_attempted',False)),
                     hand_roi_found=int(getattr(lm,'hand_roi_found',0)),
                     hand_roi_error=getattr(lm,'hand_roi_error',''))
            f.update(state['age'].update(track.box, f.get('face_width', math.nan), h,
                                         evidence_ok=pid not in ambiguous))
            obj_result = None
            # Landmarks are in original coordinates; quality crops must use that same image.
            f.update(self._timed('quality_s',state['quality'].measure,rgb,lm,f,whole))
            if state['error']:
                f['quality_reasons'].append('landmark model unavailable')
            # Something at the mouth that YOLO may not have boxed (vision/mouth_net.py); asked only when time is left.
            if (self.mouth_net.ready and f.get('mouth_visible') and pid not in ambiguous
                    and (extra_deadline is None or time.perf_counter() < extra_deadline)):
                try:
                    p = self._timed('mouth_net_s', self.mouth_net, rgb, (f.get('mouth_x', math.nan), f.get('mouth_y', math.nan)),
                                    f.get('face_width', math.nan))
                except Exception as exc:        # an extra sign only: the rest of the app goes on without it
                    self.mouth_net.net, self.mouth_net.error, p = None, type(exc).__name__, None
                if p is not None:
                    f.update(mouth_net_food=p[1], mouth_net_other=p[2])
            objects = assigned[pid]
            f['mouth_claimed'] = bool(not f.get('hand_ok') and any(id(d) in mouth_ids for d in objects))
            # Knife/scissors linked to this person's hand (rules.held_sharp_*): the processor raises
            # DANGER for a confident one wherever the hand is. Ambiguous ownership never counts.
            rules = self.cfg.get('rules', {})
            sharp = max((d for d in objects if d.label in rules.get('held_sharp_labels', [])),
                        key=lambda d: d.confidence, default=None)
            if sharp is None or pid in ambiguous:
                f.update(held_sharp_label='', held_sharp_conf=math.nan, held_sharp_confident=False)
            else:
                f.update(held_sharp_label=sharp.label, held_sharp_conf=sharp.confidence,
                         held_sharp_confident=sharp.confidence >= rules.get('held_sharp_min_conf', .6))
            # A fork in the hand (rules.held_caution_labels) raises only CAUTION; at the mouth the
            # mouth rule can still make it DANGER.
            held = max((d for d in objects if d.label in rules.get('held_caution_labels', [])),
                       key=lambda d: d.confidence, default=None)
            if held is None or pid in ambiguous:
                f.update(held_caution_label='', held_caution_confident=False)
            else:
                f.update(held_caution_label=held.label,
                         held_caution_confident=held.confidence >= rules.get('held_sharp_min_conf', .6))
            obj, proximity = None, None
            if objects:
                # Select by visible mask proximity, so a long object's tip is not missed.
                ranked = [(object_proximity(d,lm,f,self.cfg.get('quality',{})),d) for d in objects]
                last_box, last_label = state['object_box'], state.get('object_label')
                decisive = self.steady_names.may_rename
                proximity, obj = ranked[pick_object(
                    objects, [p['object_d_relative'] if math.isfinite(p['object_d_relative']) else
                              p['candidate_object_d_relative'] for p, _ in ranked],
                    [p['object_face_widths'] for p, _ in ranked], self.cfg,
                    None if last_box is None else lambda d: _same_object(last_box, last_label, d, decisive))]
                if last_box is not None and not _same_object(last_box, last_label, obj, decisive):
                    state['processor'].reset(keep_held_sharp=True)
                    self._clear_classification(state)
                    f['history_reset'] = f['object_switched'] = True
                    state['mask_evidence'].reset()
                state['object_box'], state['object_label'] = obj.box, obj.label
                last = state.get('classified')
                recent = (last is not None and not f.get('history_reset') and
                          state['processor'].obj is not None and
                          0 <= t-last[0] < self.cfg.get('cascade', {}).get('classify_interval_s', .1) and
                          iou(last[1], obj.box) >= .5)
                # Same object classified moments ago: the processor keeps that result (valid 1 s).
                classification_budget=max(self.cfg.get('cascade',{}).get('classify_min_budget_s',.04),
                                          getattr(self,'_classifier_cost_s',0.))+.01
                if (self.classifier is not None and pid not in ambiguous and not recent
                        and (extra_deadline is None or extra_deadline-time.perf_counter()>=classification_budget)):
                    try:
                        box = tuple(int(v) for v in obj.box)
                        box = (max(0,box[0]),max(0,box[1]),min(w,box[2]),min(h,box[3]))
                        if box[2]-box[0] > 8 and box[3]-box[1] > 8:
                            known = self.second_opinion.answers.get(box)       # asked about it moments ago
                            obj_result = (describe(known, self.classifier) if known is not None
                                          else self._timed('classifier_s', self.classifier, rgb, box))
                            state['classified'] = (t, obj.box)
                        else:
                            self._clear_classification(state)
                            f['quality_reasons'].append('object crop too small for classification')
                        self.classifier_error = ''
                        state['classifier_error'] = ''
                    except Exception as exc:
                        self.classifier_error = type(exc).__name__
                        state['classifier_error'] = self.classifier_error
                        self._clear_classification(state)
                        f['classifier_ok'] = False
            else:
                state['object_box'] = None
                state['processor'].obj = None
                state.pop('classified', None)
                state.pop('obj_result', None)
            if pid in ambiguous:
                f['history_reset'] = True
                state['processor'].reset()
                self._clear_classification(state)
                state['geometry'].__init__()
                state['mask_evidence'].reset()
            # Full-size pixels for the two-camera check; replaced on every frame, never stored.
            if lm is not None:
                self.geometry_inputs[pid] = (obj.mask if obj is not None else None, lm.hands)
            raw_proximity=proximity if proximity is not None else object_proximity(obj,lm,f,self.cfg.get('quality',{}))
            f.update(state['mask_evidence'].apply(obj,t,raw_proximity))
            if f['mask_reliable'] and not f['mask_temporally_stable']:
                f['quality_reasons'].append('object mask not temporally stable')
            f['object_present'] = obj is not None
            f['same_label_objects'] = sum(1 for d in scene.objects if d.label == obj.label) if obj is not None else 0
            f['object_detector_source'] = obj.source if obj is not None else ''
            f.setdefault('evidence_source', 'mask' if f.get('proximity_evidence') else '')
            d_object = (f['object_d_relative'] if f.get('proximity_evidence')
                        else f.get('candidate_object_d_relative', math.nan))
            hand_distance = f.get('d_face_width',math.nan)
            d_exit = self.cfg['temporal']['d_exit']
            suspicious_hand = math.isfinite(hand_distance) and hand_distance <= d_exit
            if (obj is None and suspicious_hand and pid not in ambiguous
                    and (extra_deadline is None or time.perf_counter()<extra_deadline)):
                hand_result = self._hand_crop_fallback(state, rgb, f, t)
                if hand_result is not None:
                    obj_result = hand_result
            # Keep both distances for diagnostics/suspicion. Only a reliable visible
            # object mask can establish proximity evidence; classification is contextual.
            if obj is not None and obj_result is not None:
                state['obj_result'] = (t, obj_result)
            # Classification cannot upgrade a weak mask/box or hand position to contact evidence.
            f['d_object'], f['d_hand'] = d_object, hand_distance
            f['distance_source'] = 'object' if math.isfinite(d_object) else 'hand'
            if not f['proximity_evidence'] and (obj is not None or suspicious_hand):
                f['quality_reasons'].append('no reliable held-object mask evidence')
            f['classifier_ok'] = self.classifier is not None and not state['classifier_error']
            if processing_deadline is not None and time.perf_counter() > processing_deadline:
                f.update(frame_valid=False, mouth_visible=False, proximity_evidence=False)
                f['quality_reasons'].append('frame expired during inference')
                obj_result = None
                self._clear_classification(state)
                state['mask_evidence'].reset()
            out = self._apply_age(state['processor'].step(f, obj_result), state)
            f['ignored_adult'] = out['ignored_adult']
            f.update({k:out[k] for k in ('hazard_status','hazard_type','hazard_policy_version','hazard_source','risk_distance_source',
                                         'food','eating','object_harm')})
            out.update(person_id=pid, box=track.box, session_id=self.session_id, visible=True)
            state['box'] = track.box
            f.update({k: obj_result.get(k, math.nan) if obj_result else ('' if k == 'obj_class' else math.nan)
                      for k in OBJ_COLUMNS})
            state['features'] = f
            rows.append(f)
            outputs.append(out)
        for pid in list(self.states):
            if pid in active_ids:
                continue
            state = self.states[pid]
            f = dict(state['features'])
            f.update(t=t, schema_version=2, person_id=pid, session_id=self.session_id,
                     face_ok=0, mouth_visible=False, frame_valid=valid, source_ok=source_ok,
                     person_left=pid in retired, received_t=received_t if received_t is not None else t,
                     frame_age_s=frame_age_s)
            f['object_present'] = False
            f.update(hand_roi_attempted=False,hand_roi_found=0,hand_roi_error='')
            f['tracked'] = False   # held ID, not detected in this frame
            f.update(proximity_evidence=False,mask_reliable=False,object_d_relative=math.nan,
                     object_d_px=math.nan,detector_ok=self.detector.ok,
                     classifier_ok=self.classifier is not None and not state['classifier_error'])
            for column in OBJ_COLUMNS:
                f[column] = '' if column == 'obj_class' else math.nan
            out = self._apply_age(state['processor'].step(f), state)
            # held ID: not detected in this frame (kept so a brief miss does not reset its history)
            out.update(person_id=pid, session_id=self.session_id, visible=False, box=state.get('box'))
            rows.append(f)
            if pid not in retired:
                outputs.append(out)
            if pid in retired or not source_ok:
                self._release_landmarks(state)
                del self.states[pid]
        inference_s = time.perf_counter()-start
        from childsafe.runtime.resources import peak_memory_bytes
        memory = peak_memory_bytes()
        if self.classifier is not None:
            self.classifier_error = next((state['classifier_error'] for state in self.states.values()
                                          if state['classifier_error']), '')
        for f in rows:
            f['inference_s'] = inference_s
            f.update({name:self.timings.get(name,0.) for name in ('detector_s','landmarks_s','classifier_s','quality_s')})
            f['other_s'] = max(0.,inference_s-sum(self.timings.values()))
            f['peak_process_memory_bytes'] = memory
        # A later person's work may expire the whole shared source sample.
        expired = processing_deadline is not None and time.perf_counter() > processing_deadline
        if processing_deadline is not None:
            self._lighten(time.perf_counter() > extra_deadline or frame_age_s > stale_s)
        if expired:
            outputs = []
            for f in rows:
                f.update(frame_valid=False,mouth_visible=False,face_ok=False,hand_ok=False,
                         proximity_evidence=False,history_reset=False,d_last_mouth=math.nan)
                f.setdefault('quality_reasons',[]).append('frame expired during inference')
                state = self.states.get(f['person_id'])
                if state is not None:
                    if f['person_id'] in prior_processors:
                        state['processor'] = prior_processors[f['person_id']]
                    else:
                        state['processor'].reset()
                    self._clear_classification(state)
                    state['mask_evidence'].reset()
                    result = self._apply_age(state['processor'].step(f), state)
                    result.update(person_id=f['person_id'],session_id=self.session_id,
                                  visible=False,box=state.get('box'))
                    outputs.append(result)
        # People judged adults are still drawn (persons) but do not count towards the frame's
        # level or observation: with only adults in view nothing about a child can be concluded.
        considered = [o for o in outputs if not o.get('ignored_adult')]
        level = max((o['level'] for o in considered), default=0)
        quality = 'unobservable' if not considered else (
            'unobservable' if any(o['observation'] == 'unobservable' for o in considered) else
            'degraded' if any(o['observation'] == 'degraded' for o in considered) else 'observable')
        aggregate = dict(t=t, level=level, reason='; '.join(sorted({o['reason'] for o in considered if o['reason']})),
                         observation=quality, green=bool(considered) and all(o['green'] for o in considered),
                         persons=outputs, feature_rows=rows, inference_s=inference_s, expired=expired,
                         calibrated=self.cfg.get('quality',{}).get('calibrated',False),
                         observation_reasons=sorted({r for o in considered for r in o['observation_reasons']}),
                         d=math.nan, near=False, dwell=0., obj_status='none', obj_class='', p_unsafe=math.nan)
        if outputs and not considered:
            aggregate['reason'] = 'only adults in view'
        # Level for phone notifications: a CAUTION that is only someone eating stays on screen but
        # is not pushed (food.notify_phone false), so a meal does not buzz the phone every bite. Nor is a
        # cup, a bottle or another object that object_harm keeps off the phone.
        quiet_food = not self.cfg.get('food', {}).get('notify_phone', True)
        phone = [o for o in considered if not (quiet_food and o.get('eating')) and not o.get('quiet')]
        aggregate['notify_level'] = max((o['level'] for o in phone), default=0)
        aggregate['notify_reason'] = '; '.join(sorted({o['reason'] for o in phone if o['reason']}))
        if not outputs:
            aggregate['reason'] = 'no observable person; detector limited' if not self.detector.ok else 'no observable person'
            # Preserve empty/failed source intervals in replay and coverage denominators.
            f = dict(t=t,schema_version=2,person_id=0,session_id=self.session_id,source_ok=source_ok,
                     frame_valid=valid,mouth_visible=False,face_ok=0,hand_ok=0,
                     detector_ok=self.detector.ok,classifier_ok=self.classifier is not None,
                     frame_age_s=frame_age_s,inference_s=inference_s,
                     received_t=received_t if received_t is not None else t)
            rows.append(f)
            f.update({name:self.timings.get(name,0.) for name in ('detector_s','landmarks_s','classifier_s','quality_s')})
            f['other_s'] = max(0.,inference_s-sum(self.timings.values()))
            f['peak_process_memory_bytes'] = memory
        for f in rows:
            f.update(self.provenance)
            f.update(detector_calls=self.detector_calls,roi_detector_calls=self.roi_passes,
                     roi_budget_skips=self.roi_budget_skips)
        return scene, rows[0] if rows else {}, aggregate

    def close(self):
        if getattr(self, '_people_workers', None) is not None:
            self._people_workers.shutdown()
            self._people_workers = None
        for state in self.states.values():
            if state['landmarks'] is not None:
                state['landmarks'].close()
                state['landmarks'] = None
        for lm in self._landmark_pool:
            lm.close()
        self._landmark_pool.clear()
