"""An object detector for the names in configs/ten_vat.txt (YOLOE with those names fixed by scripts/build_many_names.py).

Two uses on one picture: `look` finds objects YOLO's 80 names do not cover, and the returned Look can say how well each of
our names fits any box, also one another detector found. At run time it is an ordinary YOLO network: the text encoder that
turned the names into weights is not needed and not loaded.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch


@dataclass
class Found:
    box: tuple
    score: float
    mask: np.ndarray | None
    name: int = -1              # position of its best name


class _Raw(torch.nn.Module):
    """Boxes (corners), name scores, mask weights and mask parts, before any choice."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        (_, _), raw = self.model(x)
        raw = raw.get('one2one', raw)
        box = self.model.model[-1]._get_decode_boxes(raw)
        centre, size = box[:, :2], box[:, 2:]
        return torch.cat([centre - size / 2, centre + size / 2], 1), raw['scores'], raw['mask_coefficient'], raw['proto']


class Look:
    """What the detector saw in one picture."""

    def __init__(self, boxes, scores, weights, parts, scale, cells, shape):
        self.boxes, self.scores, self.weights, self.parts = boxes, scores, weights, parts     # (n, 4), (names, n), (32, n), (32, h, w)
        self.scale, self.cells, self.shape = scale, cells, shape           # network pixels per picture pixel, mask cells per network pixel
        self.best = scores.amax(0)

    def objects(self, min_score=.25, most=20, same=.6) -> list[Found]:
        """The best boxes, one per object whatever its names, with masks at the size of the picture."""
        from torchvision.ops import nms
        floor = float(np.log(min_score / (1 - min_score)))
        keep = (self.best > floor).nonzero()[:, 0]
        if not len(keep):
            return []
        keep = keep[self.best[keep].argsort(descending=True)[:200]]
        keep = keep[nms(self.boxes[keep], self.best[keep], same)[:most]]
        height, width = self.shape
        boxes = (self.boxes[keep] / self.scale).cpu().numpy()
        scores, names = self.best[keep].sigmoid().cpu().numpy(), self.scores[:, keep].argmax(0).tolist()
        masks = (self.weights[:, keep].T.float() @ self.parts.flatten(1).float()).view(len(keep), *self.parts.shape[1:]).cpu().numpy()
        cells_per_pixel = self.scale * self.cells
        out = []
        for (x0, y0, x1, y1), score, cells, name in zip(boxes, scores, masks, names):
            x0, y0, x1, y1 = max(0., x0), max(0., y0), min(width, x1), min(height, y1)
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            part = cells[:max(1, round(height * cells_per_pixel)), :max(1, round(width * cells_per_pixel))]
            grid = cv2.resize(part, (width, height), interpolation=cv2.INTER_LINEAR) > 0
            mask = np.zeros((height, width), bool)
            a, b, c, d = int(y0), int(np.ceil(y1)), int(x0), int(np.ceil(x1))
            mask[a:b, c:d] = grid[a:b, c:d]
            out.append(Found((float(x0), float(y0), float(x1), float(y1)), float(score), mask, name))
        return out

    def names_of(self, boxes, overlap=.55):
        """(len(boxes), names) scores where the detector had a box at that place, and which of them it had."""
        if not len(boxes):
            return np.zeros((0, len(self.scores)), np.float32), np.zeros(0, bool)
        want = torch.as_tensor(np.asarray(boxes, np.float32), device=self.boxes.device) * self.scale
        low, high = torch.max(want[:, None, :2], self.boxes[None, :, :2]), torch.min(want[:, None, 2:], self.boxes[None, :, 2:])
        shared = (high - low).clamp(0).prod(2)
        area = (want[:, 2:] - want[:, :2]).prod(1)[:, None] + (self.boxes[:, 2:] - self.boxes[:, :2]).prod(1)[None] - shared
        fits = torch.where(shared / area.clamp(1e-6) >= overlap, self.best[None], torch.tensor(-99., device=self.best.device))
        value, index = fits.max(1)
        return self.scores[:, index].T.float().cpu().numpy(), (value > -6.).cpu().numpy()


class OpenNameDetector:
    def __init__(self, path, device='cuda', size=640):
        self.error, self.names, self.checksum, self.size, self.device = '', [], '', size, torch.device(device)
        self._run, self._half = None, self.device.type == 'cuda'
        try:
            data = Path(path).read_bytes()
            self.checksum = hashlib.sha256(data).hexdigest()
            from ultralytics import YOLOE
            wrapped = YOLOE(str(path))
            self.names = list(wrapped.names.values())
            model = wrapped.model.to(self.device).eval()
            model.fuse()
            model.requires_grad_(False)
            self._run = _Raw(model.half() if self._half else model).eval()
        except Exception as exc:
            self.error = type(exc).__name__

    @property
    def ok(self):
        return self._run is not None and not self.error

    def speed_up(self):
        """A recorded copy of the network: less Python per frame. Kept only if it gives the same answers."""
        if not self.ok or isinstance(self._run, torch.jit.ScriptModule):
            return self
        x = torch.rand(1, 3, self.size, self.size, device=self.device)
        x = x.half() if self._half else x
        with torch.no_grad():
            wanted = self._run(x)
            fast = torch.jit.freeze(torch.jit.trace(self._run, x, check_trace=False, strict=False))
            for _ in range(3):
                got = fast(x)
            if all(torch.allclose(a.float(), b.float(), atol=.05, rtol=.02) for a, b in zip(wanted, got)):
                self._run = fast
        return self

    @torch.inference_mode()
    def look(self, rgb) -> Look | None:
        if not self.ok:
            return None
        height, width = rgb.shape[:2]
        scale = self.size / max(height, width)
        new = max(1, round(width * scale)), max(1, round(height * scale))
        small = cv2.resize(rgb, new, interpolation=cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA) if new != (width, height) else rgb
        square = np.full((self.size, self.size, 3), 114, np.uint8)
        square[:new[1], :new[0]] = small
        x = torch.from_numpy(square).to(self.device).permute(2, 0, 1)[None]
        x = (x.half() if self._half else x.float()) / 255
        try:
            boxes, scores, weights, parts = self._run(x)
        except Exception as exc:
            self.error = type(exc).__name__
            return None
        return Look(boxes[0].T.float(), scores[0].float(), weights[0], parts[0], scale, parts.shape[-1] / self.size, (height, width))


# Never somebody's object: what is worn, people and their bodies, animals, and what stands around.
AROUND = ('đồ mặc', 'người, vật xung quanh', 'cây, con vật')


class MissedObjects:
    """Objects YOLO has no box for in the zoomed picture of a hand and a mouth. Added to YOLO's, never instead of them."""

    def __init__(self, detector: OpenNameDetector, cfg):
        from childsafe.vision.vocabulary import COCO_SPELLING, read
        c = cfg.get('detector', {}).get('open_names', {})
        self.detector, self.min_score = detector, c.get('min_conf', .3)
        self.at_least = cfg.get('detector', {}).get('object_min_conf', .35)
        skip, known = set(c.get('skip', [])), read()
        self.wanted = [n in known and known[n][1] not in AROUND and n not in skip for n in detector.names]
        back = {ours: yolos for yolos, ours in COCO_SPELLING.items()}
        self.labels = [back.get(n, n) for n in detector.names]          # the rules know YOLO's spelling

    def __call__(self, rgb, found):
        """`found`: what YOLO saw in this picture."""
        from childsafe.vision.detection import Detection
        from childsafe.vision.tracking import iou
        look = self.detector.look(rgb)
        if look is None:
            return []
        return [Detection(o.box, self.labels[o.name], max(o.score, self.at_least), o.mask, 'open names')
                for o in look.objects(self.min_score)
                if self.wanted[o.name] and all(iou(o.box, d.box) <= .5 for d in found if d.label != 'person')]
