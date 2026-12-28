"""A face is not called blurred only because the camera gave it more pixels."""
from types import SimpleNamespace

import cv2
import numpy as np

from childsafe.config import load_config
from childsafe.vision.elevated import ElevatedQuality


def judge(picture, **changes):
    n = picture.shape[0]
    frame = np.full((n + 80, n + 80, 3), 120, np.uint8)
    frame[40:40 + n, 40:40 + n] = picture
    face = np.zeros((478, 3), np.float32)
    face[:, :2] = 40 + n / 2
    face[0, :2], face[1, :2] = 40, 40 + n - 1
    lm = SimpleNamespace(face=face, hands=[], scale=1., t=0.)
    out = ElevatedQuality({**load_config()['quality'], **changes}).measure(frame, lm, {'face_width': float(n)})
    return 'blurred image' in out['quality_reasons']


def drawn(n, blur=0.):
    """The same face-like picture at n pixels; blur is a share of the face width."""
    noise = np.random.default_rng(0).integers(60, 190, (32, 32), np.uint8)
    big = cv2.resize(noise, (512, 512), interpolation=cv2.INTER_CUBIC)
    if blur:
        big = cv2.GaussianBlur(big, (0, 0), blur * 512)
    return cv2.cvtColor(cv2.resize(big, (n, n), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2RGB)


def test_a_sharp_face_is_accepted_at_every_size():
    assert [judge(drawn(n)) for n in (48, 64, 160, 320, 480)] == [False] * 5


def test_the_old_way_refused_the_same_face_close_to_the_camera():
    assert judge(drawn(480), sharpness_face_px=0)


def test_a_really_blurred_face_is_refused_at_every_size():
    assert [judge(drawn(n, blur=.08)) for n in (48, 64, 160, 320, 480)] == [True] * 5
