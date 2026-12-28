"""A second look at the mouth itself: is something there that YOLO did not box?

A small network reads one square of the picture around the mouth and says nothing (or a bare hand) / food or
drink / another object. It never names the object and never raises more than CAUTION (rules.mouth_net_*).
Without its weights file, or with mouth_net.enabled false, the app works as before.
"""
from __future__ import annotations

import logging
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
WIDE, WIDE_PX = 3.4, 320        # how the training crops were cut: face widths, pixels


def mouth_square(rgb, mouth, face_width, side=2.5, px=160):
    """The crop in the two steps used for training, so the network sees the same kind of picture."""
    k = WIDE_PX / (WIDE * face_width)
    first = np.float32([[k, 0, WIDE_PX / 2 - mouth[0] * k], [0, k, WIDE_PX / 2 - mouth[1] * k]])
    wide = cv2.warpAffine(rgb, first, (WIDE_PX, WIDE_PX), flags=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR,
                          borderValue=(114, 114, 114))
    z = px / (WIDE_PX * side / WIDE)
    second = np.float32([[z, 0, px / 2 - WIDE_PX / 2 * z], [0, z, px / 2 - WIDE_PX / 2 * z]])
    return cv2.warpAffine(wide, second, (px, px), flags=cv2.INTER_AREA, borderValue=(114, 114, 114))


@lru_cache(maxsize=2)
def load(path, device):
    """One copy in memory, also when two cameras each have their own pipeline."""
    import torch
    import torchvision
    saved = torch.load(path, map_location='cpu', weights_only=True)
    net = torchvision.models.resnet50()
    net.fc = torch.nn.Sequential(torch.nn.Dropout(.3), torch.nn.Linear(2048, 3))
    net.load_state_dict(saved['state'])
    net = net.eval().to(device)
    return net.half() if device == 'cuda' else net, float(saved['side']), int(saved['px'])


class MouthNet:
    def __init__(self, cfg, device=None):
        self.cfg = cfg.get('mouth_net', {}) or {}
        self.net, self.error = None, ''
        path = ROOT / self.cfg.get('file', 'models/mouth_v1.pt')
        if not self.cfg.get('enabled', False):
            return
        if not path.is_file():
            self.error = 'no weights file'
            logging.getLogger(__name__).warning('mouth network off: %s not found', path.name)
            return
        import torch
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.half = self.device == 'cuda'
        self.net, self.side, self.px = load(path, self.device)
        self.torch = torch
        self.mean = torch.tensor([.485, .456, .406], device=self.device).view(1, 3, 1, 1) * 255
        self.std = torch.tensor([.229, .224, .225], device=self.device).view(1, 3, 1, 1) * 255

    @property
    def ready(self):
        return self.net is not None

    def warm_up(self):
        """The first call costs about a second; pay it before the camera starts."""
        if self.ready:
            try:
                self(np.zeros((320, 320, 3), np.uint8), (160., 160.), 94.)
            except Exception as exc:
                self.net, self.error = None, type(exc).__name__

    def __call__(self, rgb, mouth, face_width):
        """(nothing, food or drink, other object), adding up to 1; None when the face is too small to tell."""
        if not (math.isfinite(face_width) and all(map(math.isfinite, mouth))
                and face_width >= self.cfg.get('min_face_px', 24)):
            return None
        torch = self.torch
        crop = mouth_square(rgb, mouth, face_width, self.side, self.px)
        x = torch.from_numpy(np.stack([crop, crop[:, ::-1]]).copy()).to(self.device).permute(0, 3, 1, 2).float()
        x = (x - self.mean) / self.std
        with torch.inference_mode():
            p = self.net(x.half() if self.half else x).float().mean(0).softmax(0)
        return tuple(float(v) for v in p.cpu())
