"""Local-only instance segmentation adapter. Never implicitly downloads weights."""
from dataclasses import dataclass
from pathlib import Path
import hashlib
import time

import cv2
import numpy as np

# COCO has no pen class; a held pen comes back as 'toothbrush'. Show that class as 'pen'. It is a
# renamed COCO class, not a trained pen detector: forks and other thin objects can land here too.
LABEL_ALIASES = {'toothbrush': 'pen'}


@dataclass
class Detection:
    box: tuple[float, float, float, float]
    label: str
    confidence: float
    mask: np.ndarray | None = None  # full-image binary mask (objects only; people use the box)
    source: str = 'primary'
    name: str = ''                  # a finer name from configs/ten_vat.txt (vision/many_names.py), '' when unsure
    name_conf: float = 0.
    kind: str = ''                  # 'food' or 'hazard' when the finer names agree on it


def _pick_device(device):
    if device not in (None, '', 'auto'):
        return device
    try:
        import torch
        return 0 if torch.cuda.is_available() else 'cpu'
    except Exception:
        return 'cpu'


def select_weights(dc):
    """Detector weights for this machine: `weights_gpu` when CUDA is available, or `weights_gpu_fast` if that file is
    missing; otherwise `weights` (the small CPU / weak-device model)."""
    weights = dc.get('weights', 'models/yolo11n-seg.pt')
    gpu = next((w for w in (dc.get('weights_gpu'), dc.get('weights_gpu_fast')) if w and Path(w).is_file()), None)
    if gpu and dc.get('device', 'auto') in (None, '', 'auto', 0, '0', 'cuda', 'cuda:0'):
        try:
            import torch
            if torch.cuda.is_available():
                return gpu
        except Exception:
            pass
    return weights


def describe_selection(dc):
    """Explain automatic selection using file names only, without loading a model.

    This is configuration/device information, not evidence of successful inference.
    A missing GPU model must be visible when a CUDA machine falls back to the base model.
    """
    selected = select_weights(dc)
    requested = dc.get('weights_gpu')
    device = _pick_device(dc.get('device', 'auto'))
    gpu_device = device not in (None, '', 'auto', 'cpu', 'intel')
    fallback = bool(gpu_device and requested and str(selected) != str(requested))
    return dict(file=Path(selected).name, device=str(device),
                gpu_file=Path(requested).name if requested else None,
                fallback=fallback,
                selection_reason=('gpu_weights_missing_or_device_not_supported' if fallback else
                                  'gpu_weights_selected' if requested and str(selected)==str(requested) else
                                  'base_weights_selected'))


def smaller_if_slow(detector, dc, make):
    """On an NVIDIA card too weak for `weights_gpu` (one pass takes longer than gpu_max_ms): the detector made from
    `weights_gpu_fast` instead. make(path) builds a detector."""
    fast, limit = dc.get('weights_gpu_fast'), dc.get('gpu_max_ms')
    if (not limit or not fast or not detector.ok or str(detector.device) in ('cpu', 'intel') or not Path(fast).is_file()
            or detector.weights_file != Path(dc.get('weights_gpu') or '').name or detector.weights_file == Path(fast).name):
        return detector
    blank, took = np.zeros((720, 1280, 3), np.uint8), []
    for _ in range(7):
        start = time.perf_counter()
        detector.detect(blank)
        took.append(1000 * (time.perf_counter() - start))
    if sorted(took[2:])[2] <= limit:                      # the first two passes prepare the card
        return detector
    smaller = make(fast)
    return smaller if smaller.ok else detector


class SegmentationDetector:
    supports_roi = True   # FramePipeline may run a second, zoomed pass on hands/mouth crops
    def __init__(self, path, confidence=.5, object_confidence=None, device='auto', imgsz=640, cpu_threads=None):
        """confidence: minimum score for people. object_confidence: minimum score for every other
        class (thin/small objects such as forks or knives often score below the person threshold;
        low-score objects only ever reach the CAUTION 'candidate' path, see quality.min_*_mask_conf)."""
        self.model = None
        self.error = ''
        self.checksum = ''
        self.confidence = confidence
        self.object_confidence = confidence if object_confidence is None else object_confidence
        self.device, self.requested_device = 'cpu', device
        self.imgsz = imgsz
        self.cpu_threads = cpu_threads
        self.weights_file = Path(path).name
        try:
            p = Path(path)
            if not p.is_file():
                raise FileNotFoundError('local segmentation weights missing')
            self.checksum = hashlib.sha256(p.read_bytes()).hexdigest()
            from ultralytics import YOLO
            self.model = YOLO(str(p))
            if self.model.task not in ('detect', 'segment'):
                raise ValueError('expected object detection or segmentation weights')
            self.device = _pick_device(device)
            self._use_intel_gpu(p)
        except Exception as exc:
            self.error = type(exc).__name__  # never log source credentials or exception URLs

    def detect(self, rgb):
        if self.model is None:
            return []
        person_conf = self.confidence
        object_conf = getattr(self, 'object_confidence', person_conf)
        try:
            self._apply_thread_budget()
            # Ultralytics numpy inputs are BGR. retina_masks preserves original resolution.
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            lower = getattr(self, 'lower', {})     # {name: confidence} for names a second look will confirm
            options = dict(conf=min(person_conf, object_conf, *lower.values()), retina_masks=True, verbose=False)
            result = None
            if getattr(self, 'intel', None) is not None:
                try:
                    result = self.intel.predict(bgr, **options)[0]
                except Exception as exc:         # e.g. a driver fault: finish this frame on PyTorch and stay there
                    self.intel, self.device, self.intel_error = None, 'cpu', type(exc).__name__
            if result is None:
                result = self.model.predict(bgr, device=getattr(self, 'device', 'cpu'),
                                            imgsz=getattr(self, 'imgsz', 640), **options)[0]
            # Lazy Ultralytics backend initialization overwrites torch CPU threads.
            self._apply_thread_budget()
            detections = []
            # One copy from the GPU for all boxes, and masks as single bits: value by value cost about 3 ms per object.
            boxes = result.boxes.cpu() if hasattr(result.boxes, 'cpu') else result.boxes
            for i, box in enumerate(boxes):
                label = result.names[int(box.cls.item())]
                label = LABEL_ALIASES.get(label, label)
                score = float(box.conf.item())
                if score < (person_conf if label == 'person' else lower.get(label, object_conf)):
                    continue
                mask = None
                # Masks are only used for held objects; skip the GPU->CPU copy for people.
                if result.masks is not None and label != 'person':
                    mask = (result.masks.data[i] > .5).cpu().numpy()
                    if mask.shape != rgb.shape[:2]:
                        mask = None
                detections.append(Detection(tuple(box.xyxy[0].cpu().tolist()), label, score, mask))
            self.error = ''
            return detections
        except Exception as exc:
            self.error = type(exc).__name__
            return []

    def _use_intel_gpu(self, path):
        """Without CUDA, prefer the GPU built into Intel processors if scripts/setup_intel_gpu.py has been run."""
        self.intel, self.intel_error, wanted = None, '', self.device == 'intel'
        if wanted or (self.device == 'cpu' and self.requested_device in (None, '', 'auto')):
            self.device = 'cpu'
            if self.imgsz == 640:
                try:
                    from childsafe.vision import intel
                    self.intel = intel.load(path, self.model.task)
                except Exception as exc:
                    self.intel_error = type(exc).__name__
            if self.intel is not None:
                self.device = 'intel-gpu'

    def _apply_thread_budget(self):
        threads = getattr(self, 'cpu_threads', None)
        if threads and self.device == 'cpu':
            import torch
            if torch.get_num_threads() != threads:
                torch.set_num_threads(threads)

    @property
    def ok(self):
        return self.model is not None and not self.error

    @property
    def names(self):
        return list(self.model.names.values()) if self.model is not None else []


def detector_hash(dc):
    """Stable provenance for primary + optional supplemental weights, never credentials."""
    paths = [select_weights(dc)]
    if dc.get('supplemental_weights'):
        paths.append(dc['supplemental_weights'])
    hashes = [hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).is_file() else 'missing'
              for p in paths]
    if len(hashes) == 1:
        return hashes[0] if hashes[0] != 'missing' else None
    return hashlib.sha256('|'.join(hashes).encode()).hexdigest()


class SupplementalDetector:
    """Preserve person detection; run the custom object head on bounded hand/mouth ROIs.

    An object-only checkpoint must never replace the person model. Box-only
    checkpoints retain mask=None and can request CAUTION, never mask confirmation.
    """
    supports_roi = True

    def __init__(self, primary, supplemental, checksum):
        self.primary, self.supplemental, self.checksum = primary, supplemental, checksum
        self.weights_file, self.device = primary.weights_file, primary.device

    def detect(self, rgb):
        return self.primary.detect(rgb)

    def detect_roi(self, rgb):
        base = self.primary.detect(rgb)
        from dataclasses import replace
        extra = [replace(d, source='supplemental') for d in self.supplemental.detect(rgb) if d.label != 'person']
        from childsafe.vision.tracking import iou
        return [d for d in base if d.label == 'person' or not any(iou(d.box, e.box) > .5 for e in extra)] + extra

    @property
    def ok(self):
        return self.primary.ok and self.supplemental.ok

    @property
    def error(self):
        return self.primary.error or self.supplemental.error

    @property
    def names(self):
        return list(dict.fromkeys(self.primary.names + self.supplemental.names))
