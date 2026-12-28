"""Whole chain on simulated cameras: probe log -> pairs, faults, events -> pass/fail sheet."""
import importlib.util
import itertools
import json
import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pandas as pd
import pytest

from childsafe.evaluation import stereo_sim as sim
from childsafe.evaluation import two_camera as tc
from childsafe.vision.stereo import MouthCheck

ROOT = Path(__file__).parents[1]
MOUTH = np.array([0., 0., 900.])


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / f'scripts/{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


score, probe = script('score_two_cameras'), script('stereo_probe')


def frames(verdicts, trial=1, attempt=1, near=1):
    return [dict(trial=trial, attempt=attempt, near1=near, verdict_both=v, reason_both='', verdict_anchor=v,
                 reason_anchor='why' if v == 'unknown' else '') for v in verdicts]


def test_plan_is_shuffled_complete_and_repeatable():
    p = tc.plan_trials(['a', 'b', 'c'], ['d', 'n'], 2, 7)
    assert len(p) == 24 and p.equals(tc.plan_trials(['a', 'b', 'c'], ['d', 'n'], 2, 7))
    assert (p.groupby('pair')['side'].apply(sorted).apply(tuple) == ('gan', 'xa')).all()
    assert list(p['side']) != ['gan', 'xa'] * 12 and list(p['trial']) == list(range(1, 25))


def test_trial_decision_uses_the_last_attempt_and_a_majority():
    log = pd.DataFrame(frames(['far'] * 3) + frames(['possible', 'possible', 'far'], attempt=2) +
                       frames(['far', 'possible', 'unknown', 'unknown'], trial=2))
    p = tc.predict_trials(log).set_index('trial')
    assert p.loc[1, 'both'] == 'possible' and p.loc[1, 'attempts'] == 2 and p.loc[1, 'far_frames_both'] == 1
    assert p.loc[2, 'both'] == 'unknown' and p.loc[2, 'reason_anchor'] == 'why'


def test_missing_trials_stay_in_the_denominator():
    labels = pd.DataFrame([dict(trial=1, pair=1, side='gan', distance_mm=5), dict(trial=2, pair=1, side='xa', distance_mm=200),
                           dict(trial=3, pair=2, side='xa', distance_mm=''), dict(trial=4, pair=2, side='gan', distance_mm='')])
    p = tc.predict_trials(pd.DataFrame(frames(['possible'], 1) + frames(['far'], 2) + frames(['far'], 4)))
    table, s = tc.score_pairs(labels, p)
    assert s['pairs'] == 2 and s['trials_missing'] == 1 and s['distance_missing'] == 2
    assert s['both']['pairs_correct'] == 1 and s['both']['near_vetoed'] == 1
    with pytest.raises(ValueError):
        tc.score_pairs(labels[labels.trial != 4], p)


def test_one_far_frame_fails_a_fault_and_unmeasured_never_passes():
    plan = pd.DataFrame([dict(trial=i, fault=f) for i, f in enumerate(tc.FAULTS, 1)])
    p = tc.predict_trials(pd.DataFrame(frames(['unknown'] * 9 + ['far'], 1) + frames(['unknown'] * 9, 2)))
    r = tc.score_faults(plan, p)
    assert list(r['pass_both']) == [False, True, False, False] and list(r['measured']) == [1, 1, 0, 0]


def test_events_count_fixed_delayed_lost_and_unlabelled_separately():
    t = np.arange(0, 60, .1)
    level, veto = np.zeros(len(t)), np.zeros(len(t), int)
    span = lambda a, b: (t >= a - 1e-9) & (t < b - 1e-9)
    for a, b in ((5, 8), (15, 18), (25, 28), (35, 38), (50, 52)):
        level[span(a, b)] = 2
    veto[span(5, 8)] = 1            # false alert fully removed
    veto[span(25, 25.3)] = 1        # true alert delayed 300 ms
    veto[span(35, 38)] = 1          # true alert lost
    log = pd.DataFrame(dict(t=t, level1=level, veto_both=0, veto_anchor=veto, mode='anchor', verdict_anchor='far',
                            reason1='near mouth', reason_anchor=''))
    labels = pd.DataFrame([dict(start=0, end=20, label='eating'), dict(start=24.9, end=29, label='unsafe_mouthing'),
                           dict(start=34.9, end=39, label='unsafe_mouthing')])
    table, s = tc.score_events(log, labels)
    assert (s['alerts_true'], s['alerts_false'], s['alerts_unlabelled']) == (2, 2, 1)
    assert s['both']['false_fixed'] == 0 and s['both']['false_new'] == 0 and s['both']['danger_lost'] == 0
    assert s['both']['added_ms_p90'] == 0. and s['both']['added_n'] == 2
    assert s['both']['near_mouth_danger_lost'] == 0
    assert s['anchor']['false_fixed'] == 1 and s['anchor']['danger_lost'] == 1 and s['danger_detected'] == 2
    assert s['anchor']['added_ms_p90'] == pytest.approx(300, abs=1) and s['anchor']['added_n'] == 1
    assert s['anchor_delta'] == dict(extra_false_fixed=1, extra_false_new=0, net_extra_false_fixed=1,
                                     extra_danger_lost=1, extra_near_mouth_danger_lost=1)
    assert s['opportunities'] == 2 and s['negative_labelled_min'] == pytest.approx(20 / 60, abs=.01)


def test_judge_never_passes_without_a_level_or_a_number():
    assert tc.judge(dict(px_max=None), dict(px=1)) == 'Chưa chốt mức'
    assert tc.judge(dict(px_max=2), None) == tc.judge(dict(px_max=2), dict(px=math.nan)) == 'Chưa đo'
    assert tc.judge(dict(px_max=2), dict(px=2)) == 'Đạt' and tc.judge(dict(px_max=2), dict(px=2.1)) == 'Không đạt'
    assert tc.judge(dict(pass_min=4), {'pass': 3}) == 'Không đạt'
    assert math.isnan(tc.worst(pd.DataFrame(dict(a=[1, ''])), 'a'))


def test_only_alerts_about_a_near_object_can_be_vetoed():
    assert probe.about_near_object('non-food object near mouth') and probe.about_near_object('unsafe object near mouth in image')
    for reason in ('knife or scissors held in hand', 'fork held in hand', 'mouth hidden by hand', '', None):
        assert not probe.about_near_object(reason)


class Scene:
    """What the simulated cameras see; `side` is switched by the test's operator between trials."""
    def __init__(self, cal):
        self.cal, self.side, self.masks = cal, 'gan', {}
        for side, z in (('gan', 885.), ('xa', 560.)):
            a, b = np.array([0, 8 * z / 900, z]), np.array([0, 90 * z / 900, z])     # same picture in camera 1
            self.masks[side] = [sim.rod_mask(cal, a, b, 5. * z / 900, cam) for cam in (1, 2)]
        self.mouth = [sim.view(cal, MOUTH, cam)[0] for cam in (1, 2)]


def stereo_rows(mouths):
    return [dict(mouth_x=x, mouth_y=y, object_label='pen', mask_reliable=True,
                 scene_objects=1, assigned_objects=1) for x, y in mouths]


@pytest.mark.parametrize('mouth_b_visible', [True, False])
def test_equal_labels_cannot_veto_when_more_than_one_object_is_detected(mouth_b_visible):
    scene = Scene(sim.rig(40))
    checker = MouthCheck(scene.cal, 40)
    rows = stereo_rows(scene.mouth)
    near = scene.masks['gan']
    probe.check_pair(checker, 0., 1, rows, [(mask, ()) for mask in near], 0., scene.mouth[1])

    # Two pens with almost the same silhouette in A. B selects the distant pen.
    rows[1]['scene_objects'] = 2
    mouth2 = scene.mouth[1] if mouth_b_visible else (math.nan, math.nan)
    result = probe.check_pair(checker, .01, 1, rows, [(near[0], ()), (scene.masks['xa'][1], ())], 0., mouth2)
    verdict = result['both' if mouth_b_visible else 'anchor']
    assert (verdict['verdict'], verdict['reason']) == ('unknown', 'object association is ambiguous between cameras')

    rows[1]['scene_objects'] = 1
    far = probe.check_pair(checker, .02, 1, rows, [(mask, ()) for mask in scene.masks['xa']], 0., mouth2)
    assert far['anchor']['verdict'] == 'far'


@pytest.mark.parametrize('mouth_b_visible', [True, False])
def test_face_occlusion_keeps_the_truncated_end_possible(mouth_b_visible):
    cal = sim.rig(40)
    mouths = [sim.view(cal, MOUTH, cam)[0] for cam in (1, 2)]
    point = MOUTH + [0., 0., -12.]
    baseline = -cal.R.T @ cal.T / cal.baseline_mm
    end = point + 300. * baseline
    mask1 = sim.rod_mask(cal, point, end, 5., 1)
    whole2 = sim.rod_mask(cal, point, end, 5., 2)
    mask2 = sim.rod_mask(cal, point + .40 * (end - point), end, 5., 2)
    y, x = np.nonzero(whole2 & ~mask2)
    rows = stereo_rows(mouths)
    checker = MouthCheck(cal, 40)
    probe.check_pair(checker, 0., 1, rows, [(mask1, ()), (whole2, ())], 0., mouths[1])

    # B's detected face covers the missing part. Face landmarks may still be
    # present when the pipeline rejects the mouth.
    rows[1].update(face_ok=True, quality_roi_x0=int(x.min()), quality_roi_x1=int(x.max()) + 1,
                   quality_roi_y0=int(y.min()) - 20, quality_roi_y1=int(y.max()) + 20)
    mouth2 = mouths[1] if mouth_b_visible else (math.nan, math.nan)
    result = probe.check_pair(checker, .01, 1, rows, [(mask1, ()), (mask2, ())], 0., mouth2)
    assert result['anchor']['verdict'] == 'possible'


def test_visible_face_roi_does_not_force_far_overlap_to_possible():
    """Real FramePipeline always sets face_ok + quality_roi around the visible mouth in both views."""
    scene = Scene(sim.rig(40))
    checker = MouthCheck(scene.cal, 40)
    rows = stereo_rows(scene.mouth)
    for row, (mx, my) in zip(rows, scene.mouth):
        row.update(face_ok=True, mouth_visible=True,
                   quality_roi_x0=int(mx - 60), quality_roi_x1=int(mx + 60),
                   quality_roi_y0=int(my - 90), quality_roi_y1=int(my + 40))
    far = probe.check_pair(checker, .01, 1, rows, [(m, ()) for m in scene.masks['xa']], 0., scene.mouth[1])
    near = probe.check_pair(checker, .02, 1, rows, [(m, ()) for m in scene.masks['gan']], 0., scene.mouth[1])
    assert far['both']['verdict'] == 'far' and far['both']['hull_mm'] > 100
    assert near['both']['verdict'] == 'possible'


def run_probe(monkeypatch, tmp_path, scene, argv, keys):
    class Capture:
        def __init__(self, cam): self.cam, self.on = cam, True
        def isOpened(self): return self.on
        def read(self):
            time.sleep(.01)
            return self.on, np.full((720, 1280, 3), self.cam, np.uint8)
        def release(self): self.on = False

    class Pipe:
        made = itertools.count()
        def __init__(self, cfg, ckpt): self.cam, self.geometry_inputs = next(Pipe.made) % 2, {}
        def process(self, rgb, t):
            mask, (x, y) = scene.masks[scene.side][self.cam], scene.mouth[self.cam]
            self.geometry_inputs = {1: (mask, [])}
            row = dict(person_id=1, tracked=True, mouth_visible=True, face_width=150., mouth_x=x, mouth_y=y, object_tip_x=x,
                       object_tip_y=y, mask_reliable=True, object_label='pen', object_conf=.8, d_object=.1,
                       scene_objects=1, assigned_objects=1)
            return None, None, dict(feature_rows=[row], persons=[dict(person_id=1, level=2, reason='non-food object near mouth')])
        def close(self): pass

    monkeypatch.setattr(probe.VideoSource, '_capture', lambda self, source: Capture(source))
    monkeypatch.setattr(probe, 'FramePipeline', Pipe)
    monkeypatch.setattr(cv2, 'imshow', lambda *a: None)
    monkeypatch.setattr(cv2, 'destroyAllWindows', lambda: None)
    monkeypatch.setattr(cv2, 'waitKey', keys)
    path = tmp_path / 'cal.json'
    scene.cal.save(path)
    monkeypatch.setattr(sys, 'argv', ['probe', '--calibration', str(path), '--max-gap-ms', '45', *argv])
    probe.main()


def test_near_far_chain_from_probe_to_sheet(monkeypatch, tmp_path):
    scene, out = Scene(sim.rig(40)), tmp_path / '25'
    score.main(['plan', '--out', str(out), '--seed', '3', '--positions', 'giua', '--orientations', 'doc'])
    sides = list(pd.read_csv(out / 'nhan_kin.csv')['side'])
    started, deadline = [], time.monotonic() + 40

    def keys(delay):
        """Operator: set the scene, press SPACE when the previous trial has ended, then quit."""
        now = time.monotonic()
        if now > deadline or (len(started) == len(sides) and now - started[-1] > 1.2):
            return ord('q')
        if len(started) < len(sides) and (not started or now - started[-1] > 1.2):
            scene.side = sides[len(started)]
            started.append(now)
            return ord(' ')
        return 255
    run_probe(monkeypatch, tmp_path, scene, ['--trials', str(len(sides)), '--trial-seconds', '.6', '--log', str(out / 'log_cap.csv')], keys)
    score.main(['pairs', '--out', str(out)])
    s = json.loads((out / 'cap_tom_tat.json').read_text(encoding='utf-8'))
    assert s['pairs'] == 2 and s['pairs_a_near_twice'] == 2 and s['trials_missing'] == 0
    assert s['both']['pairs_correct'] == s['anchor']['pairs_correct'] == 2 and s['both']['near_vetoed'] == 0
    with pytest.raises(FileExistsError):
        score.main(['pairs', '--out', str(out)])

    score.main(['sheet', '--root', str(tmp_path)])
    sheet = (tmp_path / '27/phieu.md').read_text(encoding='utf-8')
    assert sheet.count('Chưa chốt mức') == 7 and 'Đạt |' not in sheet
    (tmp_path / '27/phieu.md').unlink()
    limits = json.loads((tmp_path / 'nguong.json').read_text(encoding='utf-8'))
    limits['gan_xa'] = dict(pairs_correct_min=2, near_vetoed_max=0)
    limits['tai'] = dict(p90_gap_ms_max=300, stale_pct_max=5)
    time.sleep(.05)
    (tmp_path / 'nguong.json').write_text(json.dumps(limits), encoding='utf-8')
    score.main(['sheet', '--root', str(tmp_path)])
    sheet = (tmp_path / '27/phieu.md').read_text(encoding='utf-8')
    assert 'pairs_correct = 2, near_vetoed = 0, _of = 2, _discriminated = 2, _unknown_near = 0 | Đạt |' in sheet and '| — | Chưa đo |' in sheet
    assert 'Cảnh báo' in sheet                              # the level was written after the measurement


def test_hidden_mouth_uses_the_anchor_then_refuses_when_it_is_old(monkeypatch, tmp_path):
    scene = Scene(sim.rig(40)); scene.side = 'xa'
    start = time.monotonic()
    pressed = []

    def keys(delay):
        age = time.monotonic() - start
        if age > 4:
            return ord('q')
        if age > 2 and not pressed:
            pressed.append(1)
            return ord('h')
        return 255
    run_probe(monkeypatch, tmp_path, scene, ['--log', str(tmp_path / 'log.csv')], keys)
    log = pd.read_csv(tmp_path / 'log.csv', keep_default_na=False)
    paired = log[log['mode'] != '']
    hidden = paired[paired.hidden_b == 1]
    assert (paired[paired.hidden_b == 0].verdict_both == 'far').mean() > .9 and set(hidden.verdict_both) == {'unknown'}
    assert (hidden.verdict_anchor == 'far').any()
    assert hidden.iloc[-1].reason_anchor == 'last 3-D mouth position too old' and hidden.iloc[-1].veto_anchor == 0


def test_sheet_prefers_day_23_load_and_sync_with_day_22_fallback(tmp_path):
    (tmp_path / 'nguong.json').write_text(json.dumps({
        **tc.template_limits(),
        'tai': dict(p90_gap_ms_max=200, stale_pct_max=10),
        'dong_bo': dict(p90_abs_gap_ms_max=50, pair_pct_min=70),
    }), encoding='utf-8')
    d22 = tmp_path / '22'
    d22.mkdir()
    pd.DataFrame([dict(mode='AB', p90_gap_ms=150, stale_pct=5)]).to_csv(d22 / 'tai.csv', index=False)
    pd.DataFrame([dict(offset_ms=10, p90_abs_gap_ms=30, pair_pct=80)]).to_csv(d22 / 'dong_bo.csv', index=False)
    score.main(['sheet', '--root', str(tmp_path)])
    sheet_path = tmp_path / '27/phieu.md'
    text = sheet_path.read_text(encoding='utf-8')
    assert '1. Tải hai luồng' in text and 'p90_gap_ms = 150.0, stale_pct = 5.0 | Đạt |' in text
    assert 'p90_abs_gap_ms = 30.0, pair_pct = 80.0 | Đạt |' in text

    sheet_path.unlink()
    d23 = tmp_path / '23'
    d23.mkdir()
    pd.DataFrame([dict(mode='AB', p90_gap_ms=250, stale_pct=12)]).to_csv(d23 / 'tai.csv', index=False)
    pd.DataFrame([dict(offset_ms=12, p90_abs_gap_ms=60, pair_pct=65)]).to_csv(d23 / 'dong_bo.csv', index=False)
    score.main(['sheet', '--root', str(tmp_path)])
    text = sheet_path.read_text(encoding='utf-8')
    assert 'p90_gap_ms = 250.0, stale_pct = 12.0 | Không đạt |' in text
    assert 'p90_abs_gap_ms = 60.0, pair_pct = 65.0 | Không đạt |' in text


def test_anchor_criterion_scores_incremental_delta_over_both(tmp_path):
    """If both fixes 2 false alarms and anchor adds 0 on the B-lost episode, criterion 6 must not pass."""
    t = np.arange(0, 40, .1)
    level = np.zeros(len(t))
    veto_both, veto_anchor = np.zeros(len(t), int), np.zeros(len(t), int)
    mode = np.full(len(t), 'both', dtype=object)
    verdict_anchor = np.full(len(t), 'far', dtype=object)
    span = lambda a, b: (t >= a - 1e-9) & (t < b - 1e-9)
    for a, b in ((5, 7), (15, 17), (25, 27)):
        level[span(a, b)] = 2
    veto_both[span(5, 7)] = veto_anchor[span(5, 7)] = 1
    veto_both[span(15, 17)] = veto_anchor[span(15, 17)] = 1
    mode[span(23.5, 27.5)] = 'anchor'
    verdict_anchor[span(23.5, 27.5)] = 'possible'
    log = pd.DataFrame(dict(t=t, level1=level, veto_both=veto_both, veto_anchor=veto_anchor,
                            mode=mode, verdict_anchor=verdict_anchor,
                            reason1='non-food object near mouth', reason_anchor=''))
    labels = pd.DataFrame([dict(start=0, end=35, label='eating')])
    _, summary = tc.score_events(log, labels)
    assert summary['opportunities'] == 1
    assert summary['both']['false_fixed'] == 2 and summary['anchor']['false_fixed'] == 2
    assert summary['anchor_delta']['net_extra_false_fixed'] == 0

    (tmp_path / '26').mkdir()
    (tmp_path / '26/su_kien_tom_tat.json').write_text(json.dumps(dict(nguy_hiem=summary)), encoding='utf-8')
    (tmp_path / 'nguong.json').write_text(json.dumps({
        **tc.template_limits(),
        'b_mat_mieng': dict(opportunities_min=1, net_false_fixed_min=1, danger_lost_max=0),
    }), encoding='utf-8')
    score.main(['sheet', '--root', str(tmp_path), '--variant', 'anchor'])
    sheet = (tmp_path / '27/phieu.md').read_text(encoding='utf-8')
    assert 'net_false_fixed = 0' in sheet and '| 6. Giá trị khi B mất miệng |' in sheet
    row6 = next(line for line in sheet.splitlines() if '6. Giá trị khi B mất miệng' in line)
    assert '| Không đạt |' in row6


def test_score_pairs_separates_true_discrimination_from_unknown_near():
    labels = pd.DataFrame([
        dict(trial=1, pair=1, side='gan', distance_mm=10),
        dict(trial=2, pair=1, side='xa', distance_mm=200),
        dict(trial=3, pair=2, side='gan', distance_mm=10),
        dict(trial=4, pair=2, side='xa', distance_mm=200),
    ])
    p = tc.predict_trials(pd.DataFrame(
        frames(['possible'], 1) + frames(['far'], 2) + frames(['unknown'], 3) + frames(['far'], 4)
    ))
    table, s = tc.score_pairs(labels, p)
    assert s['both']['pairs_correct'] == 2
    assert s['both']['pairs_discriminated'] == 1
    assert s['both']['pairs_unknown_near'] == 1
    assert list(table['both_discriminated']) == [True, False]


def test_score_events_separates_held_sharp_from_near_mouth():
    t = np.arange(0, 30, .1)
    level = np.zeros(len(t))
    reason = np.full(len(t), '', dtype=object)
    span = lambda a, b: (t >= a - 1e-9) & (t < b - 1e-9)
    level[span(5, 7)] = 2
    reason[span(5, 7)] = 'knife or scissors held in hand'
    level[span(15, 17)] = 2
    reason[span(15, 17)] = 'non-food object near mouth'
    log = pd.DataFrame(dict(t=t, level1=level, veto_both=0, veto_anchor=0, mode='both',
                            verdict_anchor='possible', reason1=reason, reason_anchor=''))
    labels = pd.DataFrame([
        dict(start=4.8, end=7.2, label='unsafe_mouthing'),
        dict(start=14.8, end=17.2, label='unsafe_mouthing'),
    ])
    table, s = tc.score_events(log, labels)
    assert s['alerts_held_sharp'] == 1
    assert s['danger_detected'] == 2
    assert s['near_mouth_danger_detected'] == 1
    assert list(table['held_sharp']) == [True, False]
    assert list(table['near_mouth']) == [False, True]


def test_same_label_only_allows_unrelated_background_objects_while_strict_refuses():
    scene = Scene(sim.rig(40))
    checker_strict, checker_same = MouthCheck(scene.cal, 40), MouthCheck(scene.cal, 40)
    rows = stereo_rows(scene.mouth)
    rows[0].update(scene_objects=2, same_label_objects=1, mask_temporally_stable=True)
    rows[1].update(scene_objects=2, same_label_objects=1, mask_temporally_stable=False)
    far = scene.masks['xa']
    strict = probe.check_pair(checker_strict, .01, 1, rows, [(m, ()) for m in far], 0., scene.mouth[1])
    same = probe.check_pair(checker_same, .01, 1, rows, [(m, ()) for m in far], 0., scene.mouth[1], same_label_only=True)
    stable_req = probe.check_pair(MouthCheck(scene.cal, 40), .01, 1, rows, [(m, ()) for m in far], 0., scene.mouth[1],
                                  same_label_only=True, require_mask_stable=True)
    assert strict['both']['verdict'] == 'unknown'
    assert same['both']['verdict'] == 'far'
    assert stable_req['both']['verdict'] == 'unknown' and stable_req['both']['reason'] == 'object mask not reliable'


def test_measure_pair_stats_reports_raw_gap_and_rejection_rate():
    measure = script('measure_two_cameras')
    ta = [1.0, 2.0, 3.0, 4.0]
    taken = [1.05, 2.05, 3.05, 4.05]
    tb = [1.01, 2.02, 2.90, 3.88]  # last two exceed 50 ms gap
    stats = measure.pair_stats(ta, taken, tb, offset_s=0.0, max_gap_s=0.05,
                               tb_proc=[1.01, 2.02], tb_finished=[1.16, 2.22])
    assert stats['pair_pct'] == 50.0 and stats['rejected_pct'] == 50.0
    assert stats['p90_abs_gap_ms'] <= 20.0
    assert stats['raw_p90_abs_gap_ms'] >= 100.0
    assert stats['b_processed_pair_pct'] == 50.0
    assert stats['b_ready_delay_p90_ms'] >= 200.0


