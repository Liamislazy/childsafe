"""Faster alerts (2026-12-23): limits that fit the real frame pace, face and hands beside the object detector, and
the time the vote has watched counts as time near the mouth. Synthetic input checks the code, not recognition."""
import math
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

import childsafe.pipeline as pipeline
from childsafe.alerts.processor import DANGER, AlertProcessor
from childsafe.config import load_config
from childsafe.pipeline import FramePipeline
from childsafe.vision.detection import Detection
from test_observation import f

OTHER = dict(obj_class='other', obj_conf=.99, p_unknown_cal=.99, p_unsafe_raw=.01, p_unsafe_cal=.01)
OLD = dict(max_gap_s=.25, window_s=1/3, dropout_grace_s=.3, dwell_from_first_near=False)
NEAR, FAR = (100, 10, 300, 470), (300, 200, 380, 330)          # person boxes in a 640x480 picture


def first_danger(labels, pace, temporal=None, dwell=None, start=0.):
    """Seconds until DANGER for an object that is at the mouth from the first picture on (labels: one per picture)."""
    cfg = load_config()
    cfg['temporal'].update(temporal or {})
    if dwell:
        cfg['rules']['dwell_danger_s'] = dwell
    proc = AlertProcessor(cfg)
    for i, label in enumerate(labels):
        row = f(start + i * pace)
        row.update(object_present=bool(label), object_label=label, object_conf=.9, mask_reliable=bool(label),
                   mask_temporally_stable=bool(label), proximity_evidence=bool(label))
        if not label:
            row.update(object_d_relative=math.nan, candidate_object_d_relative=math.nan)
        if proc.step(row, OTHER)['level'] == DANGER:
            return i * pace
    return math.inf


@pytest.mark.parametrize('pace', (.1, .2, .3, .4))
def test_an_object_at_the_mouth_is_danger_at_the_pace_of_a_slow_laptop(pace):
    needed = load_config()['rules']['dwell_danger_s']
    assert needed - 1e-9 <= first_danger(['cell phone'] * 30, pace) <= needed + pace + 1e-9     # never sooner than the rule says
    if pace > .25:
        assert first_danger(['cell phone'] * 30, pace, OLD, .5) == math.inf        # what went wrong before


def test_the_clock_reading_does_not_change_the_number_of_pictures():
    """Four steps of 0.1 s must be 0.4 s whatever the time of day, not 0.39999."""
    assert {round(first_danger(['cell phone'] * 20, .1, start=s), 6) for s in (0., .3, 7.7, 1234.56, 98765.43)} == {
        load_config()['rules']['dwell_danger_s']}


def test_pictures_too_far_apart_still_never_add_up():
    assert first_danger(['cell phone'] * 30, load_config()['temporal']['max_gap_s'] + .05) == math.inf


def test_one_or_two_wrong_pictures_are_not_enough():
    for seen in (1, 2):
        assert first_danger((['cell phone'] * seen + [''] * 5) * 6, .2) == math.inf


def test_time_with_a_cup_is_not_counted_for_the_next_object():
    """The vote may have watched the cup: a new object needs its own time, from its first picture on."""
    needed = load_config()['rules']['dwell_danger_s']
    for cups in (1, 2, 8):
        assert first_danger(['cup'] * cups + ['cell phone'] * 20, .1) >= (cups - 1) * .1 + needed - 1e-9


class People:
    """Object detector with fixed person boxes per picture; `during` runs while it is busy."""
    ok = True

    def __init__(self, pictures, during=lambda: None):
        self.pictures, self.during, self.n = pictures, during, 0

    def detect(self, rgb):
        self.during()
        boxes = self.pictures[min(self.n, len(self.pictures) - 1)]
        self.n += 1
        return [Detection(box, 'person', .9) for box in boxes]


def watch(pictures, during=lambda: None, look=lambda: None, **process):
    """Run the pipeline on the pictures; returns (its outputs, the sizes each picture was searched at)."""
    sizes, outs = [], []

    class Models:
        def detect(self, rgb, t):
            sizes[-1].append(rgb.shape[:2])
            look()
            return SimpleNamespace(t=t, width=rgb.shape[1], height=rgb.shape[0], face=None, hands=[], handedness=[],
                                   face_matrix=None)

        def close(self):
            pass
    pipe = FramePipeline(load_config(), None, detector=People(pictures, during), landmark_factory=Models,
                         classifier=lambda *a: None)
    try:
        for i in range(len(pictures)):
            sizes.append([])
            limits = {k: v() for k, v in process.items()}
            outs.append(pipe.process(np.full((480, 640, 3), 140, np.uint8), i * .1, **limits)[2])
    finally:
        pipe.close()
    return outs, sizes


@pytest.mark.parametrize('boxes', ([NEAR], [NEAR, (330, 10, 600, 470)], [FAR]))
def test_face_and_hands_are_looked_for_while_the_object_detector_is_busy(boxes):
    looks, picture, together = threading.Semaphore(0), [], []

    def detector():
        picture.append(1)
        if len(picture) == 3:
            for _ in range(2 * len(boxes)):    # the looks at the first two pictures
                looks.acquire()
        if len(picture) > 2:                   # the first picture with two pictures of the same people behind it
            together.append(all(looks.acquire(timeout=1) for _ in boxes))    # true only while this is still busy
    outs, sizes = watch([boxes] * 4, during=detector, look=looks.release)
    assert together == [True, True]
    assert [len(s) for s in sizes] == [len(boxes)] * 4                    # once per person and picture, never twice
    assert all(len(o['persons']) == len(boxes) for o in outs)


def test_someone_who_moved_is_looked_for_again_where_they_are_now():
    moved = (150, 10, 350, 470)
    other = (420, 10, 620, 470)
    outs, sizes = watch([[NEAR, other]] * 3 + [[moved, other]])
    assert len(sizes[2]) == 2 and len(sizes[3]) == 3                      # only the one who moved is searched twice


def test_a_failing_early_look_is_reported_like_any_other():
    calls = []

    def look():
        calls.append(1)
        if len(calls) == 3:
            raise RuntimeError('model failed')
    outs, _ = watch([[NEAR]] * 4, look=look)
    reasons = [o['feature_rows'][0]['quality_reasons'] for o in outs]
    assert ['landmark model unavailable' in r for r in reasons] == [False, False, True, False]


def test_a_picture_answered_after_a_third_of_a_second_still_counts():
    """It used to be thrown away after 0.25 s. Extra looks still stop there, so pictures do not get slower."""
    cfg = load_config()['runtime']
    assert cfg['extra_work_s'] == .25 < cfg['stale_frame_s'] <= load_config()['temporal']['max_gap_s']
    slow = lambda: time.sleep(.3)
    outs, _ = watch([[NEAR]], during=slow, processing_deadline=lambda: time.perf_counter() + cfg['stale_frame_s'])
    assert not outs[0]['expired']
    outs, _ = watch([[NEAR]], during=slow, processing_deadline=lambda: time.perf_counter() + .25)
    assert outs[0]['expired']


def test_extra_looks_get_the_shorter_limit(monkeypatch):
    seen = {}
    monkeypatch.setattr(FramePipeline, '_zoom_detect', lambda self, rgb, scene, active, ambiguous, deadline=None:
                        seen.update(zoom=deadline) or 0)
    end = time.perf_counter() + 5
    watch([[NEAR]], processing_deadline=lambda: end)
    cfg = load_config()['runtime']
    assert abs(end - seen['zoom'] - (cfg['stale_frame_s'] - cfg['extra_work_s'])) < 1e-9


def test_people_without_a_visible_face_share_one_light_measurement(monkeypatch):
    calls, light = [], pipeline.light
    monkeypatch.setattr(pipeline, 'light', lambda rgb: calls.append(1) or light(rgb))
    outs, _ = watch([[NEAR, (330, 10, 600, 470)]] * 3)
    assert len(calls) == 3
    assert {row['brightness'] for o in outs for row in o['feature_rows']} == {light(np.full((480, 640, 3), 140, np.uint8))[0]}
