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
    assert s['both'] == dict(false_fixed=0, false_new=0, danger_lost=0, added_ms_p90=0., added_n=2)
    assert s['anchor']['false_fixed'] == 1 and s['anchor']['danger_lost'] == 1 and s['danger_detected'] == 2
    assert s['anchor']['added_ms_p90'] == pytest.approx(300, abs=1) and s['anchor']['added_n'] == 1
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
                       object_tip_y=y, mask_reliable=True, object_label='pen', object_conf=.8, d_object=.1)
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
    assert 'near_vetoed = 0, _of = 2 | Đạt |' in sheet and '| — | Chưa đo |' in sheet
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
