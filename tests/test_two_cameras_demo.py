"""The demo page with two cameras. Fake pictures and a simulated rig: nothing here says how well real cameras do."""
from collections import deque
import io
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from childsafe.alerts.processor import _held_vote
from childsafe.config import load_config
from childsafe.evaluation import stereo_sim as sim
from childsafe.pipeline import FramePipeline
from childsafe.vision.detection import Detection
from childsafe.vision.two_view import unmirror
from childsafe.web import two_cameras as duo
from childsafe.web.app import RuntimeDemo, create_app
from test_web_runtime import Landmarks

SAFE, KNIFE, EMPTY, BROKEN = 140, 200, 90, 60          # what a picture of this brightness shows to the fake detector


class Detector:
    ok = True

    def detect(self, rgb):
        shade = int(rgb[0, 0, 0])
        if shade == BROKEN:
            raise RuntimeError('camera 2 only')
        if shade == EMPTY:
            return []
        found = [Detection((0, 0, 160, 160), 'person', .99)]
        if shade == KNIFE:
            mask = np.zeros(rgb.shape[:2], bool); mask[45:60, 65:80] = True
            found.append(Detection((65, 45, 80, 60), 'knife', .99, mask))
        return found


def classifier(*_):
    return dict(p_unsafe_raw=.99, p_unsafe_cal=.99, obj_conf=.99, obj_class='knife', p_unknown_cal=0., top3=[])


def picture(shade):
    out = io.BytesIO(); Image.fromarray(np.full((160, 160, 3), shade, np.uint8)).save(out, format='PNG')
    return out.getvalue()


@pytest.fixture
def demo(monkeypatch, tmp_path):
    clock = [0.]
    for module in ('childsafe.web.app.time', 'childsafe.pipeline.time'):
        monkeypatch.setattr(module, SimpleNamespace(perf_counter=lambda: clock[0], time=time.time, strftime=time.strftime))
    monkeypatch.setattr('childsafe.web.app.newest_calibration', lambda: duo.newest_calibration(tmp_path))
    d = RuntimeDemo.__new__(RuntimeDemo)
    d.cfg = load_config(); d.cfg['quality']['min_sharpness'] = 0; d.cfg['rules']['held_sharp_labels'] = []
    d.lock, d.t0, d.clock = threading.Lock(), 0., clock
    d.paths, d.live_name, d.classifiers = {'m': 'unused.pt'}, 'm', {'m': classifier}
    d.rows, d.recording_full, d.second, d.distance, d.provenance = [], False, None, None, {}
    d.pipeline = FramePipeline(d.cfg, None, detector=Detector(), landmark_factory=Landmarks, classifier=classifier)
    make = duo.FramePipeline
    monkeypatch.setattr(duo, 'FramePipeline', lambda *a, **k: make(*a, landmark_factory=Landmarks, **k))
    yield d
    d.close()


class Page(TestClient):
    """What the page does: camera 2 ready, clock exchange, then both pictures in one body."""
    def __init__(self, demo, cameras=2):
        super().__init__(create_app(demo))
        self.demo, self.sequence = demo, 0
        if cameras == 2:
            self.ready = self.post('/api/camera/second').json()
        started = self.post('/api/camera/start', params=dict(client_t=demo.clock[0], cameras=cameras))
        self.start = started.json(); self.token = self.start['token']
        assert self.post('/api/camera/sync', params=dict(token=self.token, client_t=demo.clock[0])).status_code == 200

    def snap(self, *shades, step=.1, **extra):
        self.demo.clock[0] += step; self.sequence += 1
        bodies = [picture(s) for s in shades]
        if len(bodies) == 2:
            extra.setdefault('first', len(bodies[0]))
        return self.post('/api/frame', content=b''.join(bodies), params=dict(
            token=self.token, sequence=self.sequence, capture_t=self.demo.clock[0], **extra))


# ---------- one alert from two cameras ----------
def view(level=0, people=1, judged=True, green=False, adult=False, name='v'):
    person = dict(level=level, ignored_adult=adult, face=judged, image_observation='observable')
    return dict(people=[dict(person) for _ in range(people)], level=level, level_name=str(level), reason=name, green=green,
                observation='', caregiver_action='')


def test_higher_level_wins_whichever_camera_it_comes_from():
    for views, lead in (([view(0), view(2)], 1), ([view(2), view(1)], 0), ([view(1, judged=False), view(0)], 0)):
        out = duo.together(views)
        assert out['lead'] == lead and out['level'] == views[lead]['level'] and out['conclusive']


def test_normal_needs_a_camera_that_can_judge_everyone_seen():
    assert duo.together([view(0), view(0, judged=False)])['conclusive']              # camera 1 sees the same person well
    assert duo.together([view(0, people=0), view(0)])['lead'] == 1                   # empty next to a judged person
    assert not duo.together([view(0, people=0), view(0, people=0)])['conclusive']    # nobody anywhere
    # Camera 1 judges one person, camera 2 sees two and cannot judge them: the second child must not be hidden.
    assert not duo.together([view(0), view(0, people=2, judged=False)])['conclusive']


def test_danger_in_either_camera_raises_the_alert_and_rows_stay_apart(demo):
    for shades, lead in (((KNIFE, SAFE), 0), ((SAFE, KNIFE), 1)):
        page = Page(demo)
        states = [page.snap(*shades).json() for _ in range(12)]
        last = states[-1]
        assert last['overall']['level'] == 2 and last['overall']['lead'] == lead and last['overall']['conclusive']
        assert last['views'][1 - lead]['level'] == 0 and any(s['notify'] for s in states)
        assert not last['camera2_error'] and len(last['views']) == 2
        assert len(demo.rows) == len(demo.second.rows) == 12
        assert demo.rows is not demo.second.rows
        first, second = page.get('/api/session.csv').text, page.get('/api/session.csv?camera=2').text
        assert first != second and len(first.splitlines()) == len(second.splitlines()) == 13
        assert ('knife' in (first, second)[lead]) and ('knife' not in (first, second)[1 - lead])
        page.post('/api/camera/end', params=dict(token=page.token))


def test_phone_hears_about_the_louder_camera(demo, monkeypatch):
    heard, real = [], demo._alert
    monkeypatch.setattr(demo, '_alert', lambda out, t: heard.append(out['level']) or real(out, t))
    page = Page(demo)
    for _ in range(12):
        page.snap(SAFE, KNIFE)
    assert heard[-1] == 2 and len(heard) == 12           # one decision per moment, from camera 2


def test_camera_2_failing_leaves_camera_1_alerting(demo, monkeypatch):
    page = Page(demo)
    monkeypatch.setattr(demo.second.pipeline, 'process', lambda *a, **k: 1 / 0)
    for _ in range(12):
        out = page.snap(KNIFE, SAFE).json()
    assert out['camera2_error'] == 'ZeroDivisionError' and len(out['views']) == 1
    assert out['overall']['level'] == 2 and out['distance'] is None


def test_unknown_time_between_the_pictures_never_counts_as_the_same_moment(demo):
    page, heard = Page(demo), []
    demo.distance = type('Listen', (), {'__call__': lambda self, *a: heard.append(a[-1]), 'reset': lambda self: None})()
    for gap in ('0.02', 'nan', '-1'):
        assert page.snap(SAFE, SAFE, pair_gap=gap).status_code == 200
    assert heard[0] == .02 and heard[1] >= 1 and heard[2] >= 1


def test_wrong_bodies_are_refused(demo):
    page = Page(demo)
    assert page.snap(SAFE, SAFE, first=10 ** 7).status_code == 422
    assert page.snap(SAFE, first=5).status_code == 422                     # cut in the middle of a picture
    assert page.snap(SAFE, SAFE).status_code == 200
    page.post('/api/camera/end', params=dict(token=page.token))
    assert page.post('/api/camera/start', params=dict(client_t=demo.clock[0], cameras=3)).status_code == 422


def test_two_cameras_are_refused_before_camera_2_is_loaded(demo):
    client = TestClient(create_app(demo))
    assert client.post('/api/camera/start', params=dict(client_t=0., cameras=2)).status_code == 422


# ---------- time limits ----------
def test_two_cameras_get_longer_limits_and_one_camera_keeps_its_own(demo):
    step = duo.LIMIT_S - .03                             # too slow for one camera, normal for two on the demo laptop
    assert demo.cfg['temporal']['max_gap_s'] < step < duo.GAP_S
    page = Page(demo)
    assert page.start['stale_frame_s'] == duo.LIMIT_S
    levels = [page.snap(SAFE, KNIFE, step=step).json() for _ in range(8)]
    assert levels[-1]['overall']['level'] == 2 and levels[-1]['max_gap_ms'] == duo.GAP_S * 1000
    two_hash = demo.pipeline.provenance['config_sha256']
    page.post('/api/camera/end', params=dict(token=page.token))
    page = Page(demo, cameras=1)
    assert page.start['stale_frame_s'] == demo.cfg['runtime']['stale_frame_s'] and demo.pipeline.cfg is demo.cfg
    alone = [page.snap(KNIFE, step=step).json() for _ in range(8)]
    assert max(s['level'] for s in alone) < 2            # as before: one camera's history starts over after a long gap
    assert demo.pipeline.provenance['config_sha256'] != two_hash


def test_knife_in_hand_is_still_reported_at_the_pace_of_two_cameras(demo):
    """Away from the mouth. With the one-camera settings every frame would clear the vote of the one before."""
    demo.cfg['rules']['held_sharp_labels'] = ['knife']
    page = Page(demo)
    rules = demo.second.pipeline.cfg['rules']
    vote, step = deque(), duo.LIMIT_S - .03
    answers = [_held_vote(vote, i * step, 'knife', True, rules) for i in range(4)]
    assert answers[-1] and not _held_vote(deque([(0., 'knife')]), step, 'knife', True, demo.cfg['rules'])
    assert not _held_vote(deque([(0., 'knife')]), 2 * duo.GAP_S, 'knife', True, rules)      # a lost second still clears it
    assert demo.cfg['rules']['held_sharp_max_gap_s'] == .5 and page.start['stale_frame_s'] == duo.LIMIT_S


def test_one_camera_answers_exactly_as_without_the_second(demo):
    def run():
        page = Page(demo, cameras=1)
        out = [page.snap(KNIFE if i > 3 else SAFE).json() for i in range(12)]
        page.post('/api/camera/end', params=dict(token=page.token))
        return [(s['level'], s['reason'], s['notify'], len(s['people'])) for s in out]
    before = run()
    demo.add_second_camera()
    assert run() == before and before[-1][0] == 2


# ---------- shared networks ----------
def test_shared_networks_answer_one_thread_at_a_time():
    inside, worst = [0], [0]

    class Slow:
        def detect(self, rgb):
            inside[0] += 1; worst[0] = max(worst[0], inside[0]); time.sleep(.004); inside[0] -= 1
            return []
    pipeline = SimpleNamespace(detector=Slow(), classifier=None, _lighten=lambda late: None)
    duo.share_networks(pipeline)
    threads = [threading.Thread(target=lambda: [pipeline.detector.detect(None) for _ in range(5)]) for _ in range(4)]
    [t.start() for t in threads]; [t.join() for t in threads]
    assert worst[0] == 1


# ---------- centimetres ----------
MOUTH = np.array([0., 0., 900.])


def seen_by_both(cal, gap_mm=60., scale=1., shift2=0.):
    """What both pipelines report for a rod `gap_mm` in front of the mouth, from pictures mirrored like the page's."""
    a = MOUTH + [0., 0., -(gap_mm + 5.)]; b = a + [90., 90., -60.]
    outs, inputs, sizes = [], [], []
    for cam in (1, 2):
        w, h = (int(v * scale) for v in sim.SIZE)
        mask = sim.rod_mask(cal, a, b, 5., cam)
        if scale != 1:
            mask = np.asarray(Image.fromarray(mask).resize((w, h), Image.NEAREST))
        mouth, tip = ((sim.view(cal, p, cam)[0] + .5) * scale - .5 for p in (MOUTH, a))
        mouth = mouth + [0., shift2 if cam == 2 else 0.]
        row = dict(person_id=cam, tracked=True, mouth_visible=True, face_width=150. * scale, face_ok=False, object_label='spoon',
                   scene_objects=1, assigned_objects=1, association_ambiguous=False, mask_reliable=True, frame_valid=True,
                   mouth_x=w - 1 - mouth[0], mouth_y=mouth[1], object_tip_x=w - 1 - tip[0], object_tip_y=tip[1])
        outs.append(dict(feature_rows=[row])); inputs.append({cam: (mask[:, ::-1], [])}); sizes.append((w, h))
    return outs, inputs, sizes


@pytest.fixture
def distance(tmp_path):
    cal = sim.rig()
    cal.save(tmp_path / 'B1.json')
    return cal, duo.MouthDistance(tmp_path / 'B1.json')


@pytest.mark.parametrize('scale', [1., .5])
def test_distance_from_mirrored_pictures_matches_the_simulated_truth(distance, scale):
    cal, measure = distance
    for i in range(5):
        out = measure(i * .3, *seen_by_both(cal, 60., scale), .02)
    assert out['cm'] == pytest.approx(6.5, abs=.4) and not out['problem'] and not out['waiting']   # to the rod's axis end


def test_old_distances_are_forgotten_and_the_reason_is_told(distance):
    cal, measure = distance
    measure(0., *seen_by_both(cal), .02)
    outs, inputs, sizes = seen_by_both(cal)
    outs[1]['feature_rows'] = []
    assert measure(.5, outs, inputs, sizes, .02)['cm'] is not None        # one lost frame does not blank the number
    out = measure(2., outs, inputs, sizes, .02)
    assert out['cm'] is None and out['at_least_cm'] is None and out['waiting']


def test_cameras_that_do_not_fit_the_calibration_show_no_number(distance):
    cal, measure = distance
    for i in range(30):
        out = measure(i * .3, *seen_by_both(cal, shift2=60.), .02)
    assert out['cm'] is None and out['at_least_cm'] is None and 'đổi chỗ' in out['problem']
    outs, inputs, _ = seen_by_both(cal)
    assert 'tỉ lệ' in measure(20., outs, inputs, [(1280, 720), (640, 480)], .02)['problem']


def test_unmirror_twice_gives_the_same_row_back():
    row = dict(mouth_x=100., object_tip_x=30., quality_roi_x0=10, quality_roi_x1=60)
    mask, hand = np.random.default_rng(0).random((20, 200)) > .5, np.arange(63.).reshape(21, 3)
    once = unmirror(row, (mask, [hand]), 200)
    again, (m, hands) = unmirror(*once, 200)
    assert again == row and (m == mask).all() and np.allclose(hands[0], hand)
    assert once[0]['mouth_x'] == 99 and once[1][0][0, 0] == mask[0, -1]


def test_newest_calibration_skips_the_notes_file(tmp_path):
    assert duo.newest_calibration(tmp_path) is None
    (tmp_path / 'B1.json').write_text('{}'); (tmp_path / 'B1.meta.json').write_text('{}')
    assert duo.newest_calibration(tmp_path).name == 'B1.json'


def test_unreadable_calibration_is_told_and_alerts_go_on(demo, tmp_path):
    (tmp_path / 'B2.json').write_text('{"broken": true}')
    page = Page(demo)
    assert 'B2.json' in page.ready['error'] and page.ready['calibration'] is None
    assert page.snap(SAFE, SAFE).json()['distance'] is None


def test_distance_failure_never_stops_the_alert(demo):
    page = Page(demo)
    demo.distance = type('Broken', (), {'__call__': lambda self, *a: 1 / 0, 'reset': lambda self: None})()
    out = [page.snap(KNIFE, KNIFE).json() for _ in range(12)][-1]
    assert out['overall']['level'] == 2 and 'ZeroDivisionError' in out['distance']['problem']


def test_default_config_keeps_opt_in_breakthrough_flags_off():
    cfg = load_config()
    assert cfg['landmarks']['head_recovery'] is False
    assert cfg['runtime']['two_camera_policy'] == 'or'
    assert cfg['detector']['roi_upper_body_fallback'] is False
    assert cfg['rules']['cusum_enabled'] is False
    assert cfg['calibration']['conformal_gate'] is None


def test_stereo_failover_policy_vetoes_confirmed_2d_overlap_in_web_demo(demo, monkeypatch):
    demo.cfg['runtime']['two_camera_policy'] = 'stereo_failover'
    heard, real = [], demo._alert
    monkeypatch.setattr(demo, '_alert', lambda out, t: heard.append(out['level']) or real(out, t))
    page = Page(demo)
    # Mock distance returning confirmed stereo_both='far' with verified 3-D support
    demo.distance = type('FarStereo', (), {
        '__call__': lambda self, *a: dict(cm=18.0, at_least_cm=15.0, waiting='', problem='',
                                          stereo_both=dict(verdict='far', hull_mm=150.0, support_3d=True, reason='')),
        'reset': lambda self: None,
    })()
    states = [page.snap(KNIFE, SAFE).json() for _ in range(12)]
    last = states[-1]
    assert last['views'][0]['level'] == 2
    assert last['overall']['level'] == 0 and last['overall']['vetoed_2d_overlap'] is True
    assert last['notify'] is False and heard[-1] == 0
    page.post('/api/camera/end', params=dict(token=page.token))


def test_failover_policy_blocks_cam2_only_alert_when_cam1_judges_and_rescues_when_cam1_empty(demo, monkeypatch):
    demo.cfg['runtime']['two_camera_policy'] = 'failover'
    heard, real = [], demo._alert
    monkeypatch.setattr(demo, '_alert', lambda out, t: heard.append(out['level']) or real(out, t))
    page = Page(demo)
    # Cam 1 clearly sees a safe person; cam 2 sees knife (overlap) -> failover follows cam 1 (no false phone buzz)
    states = [page.snap(SAFE, KNIFE).json() for _ in range(12)]
    assert states[-1]['overall']['lead'] == 0 and states[-1]['overall']['level'] == 0
    assert not any(s['notify'] for s in states)
    assert all(level == 0 for level in heard)
    page.post('/api/camera/end', params=dict(token=page.token))

    # Cam 1 sees nobody (unobservable); cam 2 sees knife -> failover switches to cam 2 and alerts!
    heard.clear()
    page2 = Page(demo)
    states2 = [page2.snap(EMPTY, KNIFE).json() for _ in range(12)]
    assert states2[-1]['overall']['lead'] == 1 and states2[-1]['overall']['level'] == 2
    assert any(s['notify'] for s in states2)
    assert heard[-1] == 2
    page2.post('/api/camera/end', params=dict(token=page2.token))


