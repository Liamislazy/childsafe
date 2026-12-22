"""Module A at run time: classify a square crop around the hand (or the whole frame)."""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image

from childsafe.classifier.calibration import softmax
from childsafe.classifier.models import load_checkpoint
from childsafe.data.dataset import eval_transform


def hand_crop_box(f: dict, width: int, height: int, scale: float):
    """Square box around the hand bbox, `scale` times its larger side, clipped to the frame."""
    if np.isnan(f.get("hand_x0", np.nan)):
        return None
    cx, cy = (f["hand_x0"] + f["hand_x1"]) / 2, (f["hand_y0"] + f["hand_y1"]) / 2
    side = max(f["hand_x1"] - f["hand_x0"], f["hand_y1"] - f["hand_y0"]) * scale
    x0, y0 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    x1, y1 = int(min(width, cx + side / 2)), int(min(height, cy + side / 2))
    return (x0, y0, x1, y1) if x1 - x0 > 8 and y1 - y0 > 8 else None


def square_crop(rgb, box):
    """The whole box, centred on a grey square. The network sees a square: without the padding its
    preprocessing keeps only the middle of a long box, e.g. a piece of knife handle."""
    crop = rgb[box[1]:box[3], box[0]:box[2]]
    h, w = crop.shape[:2]
    side = max(h, w)
    out = np.full((side, side, 3), (124, 116, 104), np.uint8)
    y, x = (side - h) // 2, (side - w) // 2
    out[y:y + h, x:x + w] = crop
    return Image.fromarray(out)


class ObjectClassifier:
    def __init__(self, ckpt_path: str, device: str | None = None):
        self.path = ckpt_path
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, ck = load_checkpoint(ckpt_path, self.device)
        self.classes, self.temperature = ck["classes"], ck["temperature"]
        self.unsafe = np.array([ck["binary_map"][c] == "unsafe" for c in self.classes])
        self.unknown = np.array([ck["binary_map"][c] == "unknown" or c in ("other", "unknown", "empty_hand")
                                 for c in self.classes])
        self.tf = eval_transform(ck["img_size"], preprocessing=ck.get("preprocessing", "center_crop"))

    def _input(self, rgb, box):
        crop = Image.fromarray(rgb) if box is None else square_crop(rgb, box)
        return self.tf(crop).unsqueeze(0).to(self.device)

    @torch.no_grad()
    def _logits(self, rgb, box=None):
        return self.model(self._input(rgb, box)).float().cpu().numpy()

    @torch.no_grad()
    def logits_and_features(self, rgb, box=None):
        """Class scores and the features they come from, in one pass (features feed the object memory)."""
        features = self.model.forward_head(self.model.forward_features(self._input(rgb, box)), pre_logits=True)
        return self.model.get_classifier()(features).float().cpu().numpy(), features.float().cpu().numpy()

    @property
    def checksum(self):
        from childsafe.evaluation.sessions import file_hash
        return file_hash(self.path)

    def probabilities(self, rgb, box=None):
        """Calibrated class probabilities, for fusion."""
        return softmax(self._logits(rgb, box), self.temperature)[0]

    def __call__(self, rgb: np.ndarray, box=None) -> dict:
        from childsafe.classifier.fusion import describe
        logits = self._logits(rgb, box)
        return describe(softmax(logits, self.temperature)[0], self, raw=softmax(logits, 1.0)[0])
