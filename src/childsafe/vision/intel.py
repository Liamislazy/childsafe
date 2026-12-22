"""Run YOLO on the GPU built into Intel processors, through OpenVINO.

For laptops without an NVIDIA card. scripts/setup_intel_gpu.py converts the local weights once;
nothing is installed, downloaded or converted at run time. If anything is missing, `load` returns None
and the detector stays on PyTorch.
"""
import hashlib
from pathlib import Path

# The built-in GPU needs fixed input shapes: one for 16:9 camera frames, one for the square zoom crop.
SHAPES = {'wide': (384, 640), 'square': (640, 640)}


def folder(weights):
    p = Path(weights)
    return p.with_name(p.stem + '_intel')


def gpu_index():
    """Index of the Intel GPU in OpenVINO's list (an NVIDIA card can be listed too), or None."""
    try:
        import openvino as ov
        core = ov.Core()
        for name in core.available_devices:
            if name.startswith('GPU') and 'intel' in core.get_property(name, 'FULL_DEVICE_NAME').lower():
                return int(name.partition('.')[2] or 0)
    except Exception:
        pass
    return None


def device_name(index):
    import ultralytics
    major, minor = (int(x) for x in ultralytics.__version__.split('.')[:2])
    return f'xpu:{index}' if (major, minor) >= (8, 4) else 'intel:gpu'     # renamed in 8.4


def is_current(weights):
    """Converted models exist and were made from exactly these weights."""
    d = folder(weights)
    try:
        return ((d / 'source.sha256').read_text().strip() == hashlib.sha256(Path(weights).read_bytes()).hexdigest()
                and all((d / f'{k}_openvino_model').is_dir() for k in SHAPES))
    except OSError:
        return False


class IntelModels:
    def __init__(self, weights, index, task='segment'):
        from ultralytics import YOLO
        self.device = device_name(index)
        self.models = {k: YOLO(str(folder(weights) / f'{k}_openvino_model'), task=task) for k in SHAPES}

    def predict(self, bgr, **options):
        h, w = bgr.shape[:2]
        kind = 'wide' if w >= 1.5 * h else 'square'
        return self.models[kind].predict(bgr, device=self.device, imgsz=list(SHAPES[kind]), **options)


def load(weights, task='segment'):
    if not is_current(weights):
        return None
    index = gpu_index()
    return None if index is None else IntelModels(weights, index, task)
