"""Module A at run time: classify a square crop around the hand (or the whole frame)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from childsafe.classifier.calibration import softmax
from childsafe.classifier.models import load_checkpoint
from childsafe.data.dataset import MEAN, STD, eval_transform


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


class _Outputs(torch.nn.Module):
    """Class scores and the features they come from, in one pass (features feed the object memory). With a name branch
    also the scores of the many names; it shares the first blocks, whose result does not change."""
    def __init__(self, model, arch='', branch=None):
        super().__init__()
        self.model, self.arch, self.branch = model, arch, branch

    def forward(self, x):
        if self.branch is None:
            features = self.model.forward_head(self.model.forward_features(x), pre_logits=True)
            return self.model.get_classifier()(features), features
        from childsafe.vision.name_branch import rest, trunk
        middle = trunk(self.model, self.arch, x)
        return (*rest(self.model, self.arch, middle), self.branch(middle))


class ObjectClassifier:
    def __init__(self, ckpt_path: str, device: str | None = None, names: bool = True):
        self.path = ckpt_path
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model, ck = load_checkpoint(ckpt_path, self.device)
        self.classes, self.temperature = ck["classes"], ck["temperature"]
        self.unsafe = np.array([ck["binary_map"][c] == "unsafe" for c in self.classes])
        self.unknown = np.array([ck["binary_map"][c] == "unknown" or c in ("other", "unknown", "empty_hand")
                                 for c in self.classes])
        self.second_opinion = ck.get("second_opinion")           # see vision/second_opinion.py; fitted for this network
        self.context = ck.get("preprocessing") == "context"      # wants to see what is around the box
        if self.context:
            from childsafe.data.everyday import AsTrained
            self.tf = AsTrained(ck["img_size"])
        else:
            self.tf = eval_transform(ck["img_size"], preprocessing=ck.get("preprocessing", "center_crop"))
        self.names, branch = None, None                          # the many names, when names.pt lies next to the checkpoint
        file = Path(ckpt_path).with_name('names.pt')
        if names and file.is_file():
            from childsafe.vision.name_branch import load_names
            self.names, branch = load_names(file, self.model, ck['arch'], self.checksum, self.device)
        self._run, self._half = _Outputs(self.model, ck.get('arch', ''), branch).eval(), False
        self._sizes = ()                                         # batch sizes prepared by speed_up
        self._mean, self._std = (torch.tensor(v, device=self.device).view(3, 1, 1) for v in (MEAN, STD))

    def speed_up(self, batches=(1, 6)):
        """Live use on an NVIDIA GPU: a recorded half-precision copy. Most of the time of a small network there is Python
        and the driver starting hundreds of tiny steps; recording removes much of it. Every batch size takes some seconds
        to prepare (5 to 6 s on an RTX 3050 laptop), so other sizes are filled up to the next prepared one: six crops take
        hardly longer than one. Evaluation scripts do not call it."""
        if self.device.type != 'cuda' or self._half:
            return self
        import copy
        x = torch.rand(max(batches), 3, *self.tf(Image.new('RGB', (64, 64))).shape[-2:], device=self.device)
        # Without cuDNN: half-precision depthwise convolutions take 8 s to prepare for each batch size there, then run
        # two to three times slower than PyTorch's own.
        with torch.no_grad(), torch.backends.cudnn.flags(enabled=False):
            model = copy.deepcopy(self._run).half().eval()
            # Not frozen (torch.jit.freeze): that took 40 s more to prepare and ran no faster (24/12/2026, RTX 3050 laptop).
            fast = torch.jit.trace(model, x[:1].half(), check_trace=False)
            for n in batches:
                wanted, got = self._run(x[:n]), fast(x[:n].half())
                for i in range(0, len(got), 2):  # class scores and, with a branch, name scores
                    a, b = wanted[i].softmax(1), got[i].float().softmax(1)
                    if not torch.isfinite(b).all() or (a - b).abs().max() > .02:
                        return self              # half precision does not suit this network
                for _ in range(2):               # the first runs of each size are slow
                    fast(x[:n].half())
        self._run, self._half, self._sizes = fast, True, tuple(sorted(batches))
        return self

    @torch.no_grad()
    def forward(self, x, names=False):
        """Scores and features for a batch of prepared pictures (self.tf); with `names` also the scores of the many names."""
        x = x.to(self.device)
        if x.dtype == torch.uint8:                       # data/everyday.AsTrained
            x = (x.float() / 255 - self._mean) / self._std
        n = len(x)
        full = next((size for size in self._sizes if size >= n), n)
        if full > n:
            x = torch.cat([x, x[-1:].expand(full - n, -1, -1, -1)])
        out = self._run(x.half() if self._half else x)
        return tuple(o[:n].float().cpu().numpy() for o in (out if names else out[:2]))

    def crop(self, rgb, box):
        """The picture of one box, cut the way this checkpoint was trained."""
        if self.context:
            from childsafe.data.everyday import in_context
            return in_context(rgb, box)
        return square_crop(rgb, box)

    def _input(self, rgb, box):
        crop = Image.fromarray(rgb) if box is None else self.crop(rgb, box)
        return self.tf(crop).unsqueeze(0)

    def _logits(self, rgb, box=None):
        return self.forward(self._input(rgb, box))[0]

    def logits_and_features(self, rgb, box=None):
        return self.forward(self._input(rgb, box))

    def batch(self, rgb, boxes):
        """Calibrated class probabilities of several boxes of one frame, in one pass."""
        return softmax(self.forward(torch.stack([self.tf(self.crop(rgb, b)) for b in boxes]))[0], self.temperature)

    def batch_with_names(self, rgb, boxes):
        """The same probabilities, and for each box the scores of self.names."""
        scores, _, names = self.forward(torch.stack([self.tf(self.crop(rgb, b)) for b in boxes]), names=True)
        return softmax(scores, self.temperature), names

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
