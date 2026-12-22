import pytest
import time
import numpy as np
from childsafe.alerts.processor import AlertProcessor, DANGER
from childsafe.alerts.temporal import TimeWindow
from childsafe.config import load_config
from childsafe.runtime.source import LatestSlot, FramePacket, VideoSource


def test_slot_retains_only_latest_frame():
    slot = LatestSlot()
    for i in range(100):
        slot.publish(FramePacket(i,float(i),1))
    assert slot.take().frame == 99
    assert slot.take(timeout=0) is None


def test_time_window_never_bridges_long_gap():
    window = TimeWindow()
    assert not window(0,True)
    assert window(.1,True)
    assert not window(1,True)


def test_danger_timing_at_5_10_15_30_fps():
    starts = []
    for fps in [5,10,15,30]:
        cfg = load_config(); cfg['smoothing']['method'] = 'none'
        proc = AlertProcessor(cfg)
        first = None
        for t in np.arange(0,2,1/fps):
            out = proc.step(dict(t=float(t),face_ok=1,hand_ok=1,d_face_width=.1),
                            dict(p_unsafe_raw=.9,p_unsafe_cal=.9,obj_class='knife'))
            if out['level'] == DANGER:
                first = float(t)
                break
        assert first is not None
        starts.append(first)
    for first,fps in zip(starts,[5,10,15,30]):
        assert abs(first-starts[-1]) <= 1/fps+1e-9


def test_reconnect_increments_source_session():
    class Capture:
        def __init__(self): self.i = 0
        def isOpened(self): return True
        def read(self):
            time.sleep(.01)
            self.i += 1
            return (True,np.zeros((2,2,3))) if self.i < 3 else (False,None)
        def release(self): pass
    source = VideoSource(0,reconnect_s=.01,capture_factory=lambda _:Capture()).start()
    sessions = set()
    deadline = time.monotonic()+2
    try:
        while time.monotonic() < deadline and len(sessions) < 2:
            packet = source.read(.1)
            if packet and packet.source_ok:
                sessions.add(packet.session_id)
        assert len(sessions) >= 2
    finally:
        source.close()


@pytest.mark.parametrize('takes_compressed', [True, False])
def test_webcam_is_asked_for_compressed_video_and_a_refusal_still_opens_it(monkeypatch, takes_compressed):
    import cv2
    opened = []

    class Camera:
        def __init__(self, source, backend, wanted=None):
            self.wanted, self.sets, self.released = wanted, {}, False
            opened.append(self)
        def isOpened(self): return self.wanted is None or takes_compressed
        def set(self, key, value): self.sets[key] = value
        def release(self): self.released = True
    monkeypatch.setattr(cv2, 'VideoCapture', Camera)
    camera = VideoSource(1, 1280, 720)._capture(1)
    assert camera.isOpened()
    first = dict(zip(opened[0].wanted[::2], opened[0].wanted[1::2]))
    assert first == {cv2.CAP_PROP_FOURCC: cv2.VideoWriter_fourcc(*'MJPG'), cv2.CAP_PROP_FRAME_WIDTH: 1280,
                     cv2.CAP_PROP_FRAME_HEIGHT: 720, cv2.CAP_PROP_FPS: 30}
    if takes_compressed:
        assert len(opened) == 1
    else:
        assert opened[0].released and len(opened) == 2
        assert camera.sets == {cv2.CAP_PROP_FRAME_WIDTH: 1280, cv2.CAP_PROP_FRAME_HEIGHT: 720}
