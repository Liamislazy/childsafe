"""Unit tests for real-world 2-camera blind evaluation and real-object domain-shift scoring."""
from dataclasses import dataclass
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f'scripts/{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


live = _load('live_eval_session')
real = _load('evaluate_real_objects')


def test_blind_label_tracker_records_clean_intervals():
    tr = live.BlindLabelTracker(min_duration_s=0.1)
    assert tr.press(ord('2'), 1.0) == 'eating_drinking'
    assert tr.press(ord('1'), 10.0) == 'unsafe_mouthing'
    assert tr.press(ord(' '), 13.5) == ''
    assert tr.press(ord('3'), 20.0) == 'overlap_far'
    segs = tr.finish(25.0)
    assert len(segs) == 3
    assert [(s['label'], s['start'], s['end']) for s in segs] == [
        ('eating_drinking', 1.0, 10.0),
        ('unsafe_mouthing', 10.0, 13.5),
        ('overlap_far', 20.0, 25.0),
    ]
    df = tr.to_dataframe()
    assert list(df.columns) == ['start', 'end', 'label', 'activity'] and len(df) == 3


def test_failover_rescues_unobservable_without_blind_or_false_alarms():
    assert live.failover_level(0, 'unobservable', 2, 'observable') == (2, True)
    assert live.failover_level(0, 'observable', 2, 'observable') == (0, False)
    assert live.failover_level(2, 'observable', 0, 'unobservable') == (2, False)
    assert live.failover_level(0, 'unobservable', 0, 'unobservable') == (0, False)


def test_summarize_session_compares_cam1_failover_blind_or_stereo_and_phone():
    t = np.arange(0.0, 40.0, 0.2)
    n = len(t)
    level1 = np.zeros(n, int)
    level2 = np.zeros(n, int)
    obs1 = np.full(n, 'observable', dtype=object)
    obs2 = np.full(n, 'observable', dtype=object)
    veto_both = np.zeros(n, int)
    reason1 = np.full(n, '', dtype=object)

    span = lambda a, b: (t >= a - 1e-9) & (t < b - 1e-9)
    # 5-8s: true danger while cam1 is turned away (unobservable), cam2 catches it!
    obs1[span(5, 8)] = 'unobservable'
    level2[span(5, 8)] = 2
    # 15-18s: 2D overlap false alarm on cam2 only while both observable -> blind OR fails, failover clean
    level2[span(15, 18)] = 2
    # 25-28s: 2D overlap false alarm on cam1, stereo both vetoes it
    level1[span(25, 28)] = 2
    reason1[span(25, 28)] = 'non-food object near mouth'
    veto_both[span(25, 28)] = 1

    lvl_fo, rescued = zip(*(live.failover_level(l1, o1, l2, o2) for l1, o1, l2, o2 in zip(level1, obs1, level2, obs2)))
    log = pd.DataFrame(dict(
        t=t, level1=level1, level2=level2, obs1=obs1, obs2=obs2,
        level_failover=list(lvl_fo), level_or=np.maximum(level1, level2),
        b_rescued_unobservable=[int(r) for r in rescued],
        reason1=reason1, mode='both', verdict_anchor='far', reason_anchor='',
        veto_both=veto_both, veto_anchor=veto_both,
    ))
    labels = pd.DataFrame([
        dict(start=5.0, end=8.0, label='unsafe_mouthing', activity='prop_near_mouth'),
        dict(start=12.0, end=32.0, label='overlap_far', activity='2d_overlap_far'),
    ])
    delivery = pd.DataFrame([dict(sent_at='10:00:00', level=2, upload_s=0.2, seen_after_s=1.4, acked_after_s=4.8, reminders=0)])
    summary = live.summarize_session(log, labels, delivery)

    assert summary['streams']['cam1']['danger_detected'] == 0
    assert summary['streams']['failover']['danger_detected'] == 1
    assert summary['streams']['failover']['false_alerts'] == 1  # only the 25-28s cam1 FA
    assert summary['streams']['blind_or']['false_alerts'] == 2  # both 15-18s and 25-28s FAs!
    assert summary['stereo_events']['both']['false_fixed'] == 1
    assert summary['observability']['b_rescued_frames'] > 0
    assert summary['phone_delivery']['seen_median_s'] == 1.4
    assert summary['phone_delivery']['acked_median_s'] == 4.8

    md = live.format_summary_markdown(dict(session_id='test_01', split='dev', subject='S1', condition='dim',
                                           kind='adult', two_camera=True, blind=True), summary)
    assert 'test_01' in md and '`failover`' in md and 'delivery.csv' in md


@dataclass
class _FakeDet:
    label: str
    box: tuple


def test_evaluate_real_objects_breaks_down_by_class_condition_and_size(tmp_path):
    dim_dir = tmp_path / 'dim'
    clut_dir = tmp_path / 'cluttered'
    dim_dir.mkdir(); clut_dir.mkdir()
    img = np.full((400, 400, 3), 80, dtype=np.uint8)
    cv2.imwrite(str(dim_dir / 'a.jpg'), img)
    # 0 = knife (small: 40x40 px -> <=60px)
    (dim_dir / 'a.txt').write_text('0 0.5 0.5 0.1 0.1\n', encoding='utf-8')
    cv2.imwrite(str(clut_dir / 'b.jpg'), img)
    # 1 = cup (harmless background image, large: 160x160 px -> >120px)
    (clut_dir / 'b.txt').write_text('1 0.5 0.5 0.4 0.4\n', encoding='utf-8')

    names = {0: 'knife', 1: 'cup'}
    samples = real.load_samples_from_folder(tmp_path)
    assert len(samples) == 2

    class _FakeDetector:
        def detect(self, rgb):
            return [_FakeDet('knife', (180, 180, 220, 220))]

    class _FakeClassifier:
        def __call__(self, rgb, box):
            w = box[2] - box[0]
            return dict(obj_class='knife' if w < 100 else 'other', p_unsafe_cal=0.92 if w < 100 else 0.05)

    summary = real.evaluate_records(samples, names, detector=_FakeDetector(), classifier=_FakeClassifier())
    assert summary['images'] == 2 and summary['background_images'] == 1
    assert summary['overall']['det_hazard_recall'] == 1.0
    assert summary['overall']['clf_hazard_recall'] == 1.0
    assert summary['overall']['clf_false_danger'] == 0.0
    assert summary['false_hazard_boxes_on_background'] == 1
    assert summary['false_hazard_per_100_background'] == 100.0
    assert '<=60px' in summary['by_size'] and '>120px' in summary['by_size']
    assert 'dim' in summary['by_condition'] and 'cluttered' in summary['by_condition']

    md = real.format_markdown(summary)
    assert 'Đánh giá độ tụt miền' in md and '`dim`' in md and '`<=60px`' in md
