"""One-time setup for laptops without an NVIDIA card: convert YOLO for the GPU built into Intel processors.

    uv pip install --python .venv openvino          (about 90 MB, once)
    .venv/Scripts/python scripts/setup_intel_gpu.py

After that the app uses that GPU by itself when `detector.device` is auto and there is no CUDA GPU.
Runs offline. Prints the time per frame of both engines on this machine.
"""
import argparse
import hashlib
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import numpy as np

from childsafe.vision import intel


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--weights', type=Path, default=Path('models/yolo11n-seg.pt'))
    a = ap.parse_args()
    if not a.weights.is_file():
        sys.exit(f'missing {a.weights}')
    try:
        import openvino  # noqa: F401
    except ImportError:
        sys.exit('OpenVINO is not installed: uv pip install --python .venv openvino')
    index = intel.gpu_index()
    if index is None:
        sys.exit('No Intel GPU found by OpenVINO; the app keeps using PyTorch.')
    from ultralytics import YOLO
    out = intel.folder(a.weights)
    if not intel.is_current(a.weights):
        out.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            for kind, shape in intel.SHAPES.items():
                copy = Path(shutil.copy(a.weights, Path(tmp) / a.weights.name))
                made = YOLO(str(copy)).export(format='openvino', imgsz=list(shape), dynamic=False, device='cpu')
                target = out / f'{kind}_openvino_model'
                if target.exists():
                    shutil.rmtree(target)
                shutil.move(made, target)
        (out / 'source.sha256').write_text(hashlib.sha256(a.weights.read_bytes()).hexdigest())
    from childsafe.vision.detection import SegmentationDetector
    frame = np.random.default_rng(0).integers(0, 256, (720, 1280, 3), np.uint8)
    for name in ('cpu', 'intel'):
        det = SegmentationDetector(a.weights, .5, .35, device=name)
        times = []
        for _ in range(12):
            t = time.perf_counter(); det.detect(frame); times.append((time.perf_counter() - t) * 1e3)
        print(f'{det.device:10s} {np.median(times[2:]):6.0f} ms per 1280x720 frame', det.error or '')


if __name__ == '__main__':
    main()
