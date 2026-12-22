"""The Intel built-in GPU engine: chosen only when it is ready, and never able to stop detection."""
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest

from childsafe.vision import intel
from childsafe.vision.detection import SegmentationDetector, describe_selection


class FakeYolo:
    task, names = 'segment', {0: 'person'}

    def __init__(self, *a, **k):
        self.calls = []

    def predict(self, bgr, **options):
        self.calls.append(options)
        return [SimpleNamespace(boxes=[], names=self.names, masks=None)]


@pytest.fixture
def weights(tmp_path, monkeypatch):
    import torch
    import ultralytics
    monkeypatch.setattr(ultralytics, 'YOLO', FakeYolo)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(intel, 'gpu_index', lambda: 0)
    p = tmp_path / 'yolo.pt'
    p.write_bytes(b'weights')
    for kind in intel.SHAPES:
        (intel.folder(p) / f'{kind}_openvino_model').mkdir(parents=True)
    (intel.folder(p) / 'source.sha256').write_text(hashlib.sha256(b'weights').hexdigest())
    return p


def test_auto_uses_the_intel_gpu_and_picks_the_shape_from_the_image(weights):
    det = SegmentationDetector(weights)
    assert det.device == 'intel-gpu'
    det.detect(np.zeros((720, 1280, 3), np.uint8))
    det.detect(np.zeros((400, 400, 3), np.uint8))
    assert det.intel.models['wide'].calls[0]['imgsz'] == [384, 640]
    assert det.intel.models['square'].calls[0]['imgsz'] == [640, 640]
    assert not det.model.calls and det.ok


@pytest.mark.parametrize('case', ['explicit cpu', 'other weights', 'not converted', 'no intel gpu', 'other size'])
def test_stays_on_pytorch_when_not_ready(weights, monkeypatch, case):
    if case == 'other weights':
        weights.write_bytes(b'retrained')            # converted models would silently be the old network
    if case == 'not converted':
        (intel.folder(weights) / 'source.sha256').unlink()
    if case == 'no intel gpu':
        monkeypatch.setattr(intel, 'gpu_index', lambda: None)
    det = SegmentationDetector(weights, device='cpu' if case == 'explicit cpu' else 'auto',
                               imgsz=480 if case == 'other size' else 640)
    assert det.device == 'cpu' and det.intel is None and det.ok


def test_cuda_still_wins(weights, monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    det = SegmentationDetector(weights)
    assert det.device == 0 and det.intel is None


def test_a_driver_fault_finishes_the_frame_on_pytorch(weights):
    det = SegmentationDetector(weights)
    det.intel.predict = lambda *a, **k: 1 / 0
    assert det.detect(np.zeros((720, 1280, 3), np.uint8)) == []
    assert det.ok and det.device == 'cpu' and det.intel_error == 'ZeroDivisionError'
    assert len(det.model.calls) == 1 and det.model.calls[0]['device'] == 'cpu'


def test_asking_for_intel_is_not_reported_as_missing_gpu_weights():
    assert describe_selection(dict(weights='a.pt', weights_gpu='b.pt', device='intel'))['fallback'] is False
