"""Everyday object crops (scripts/pack_everyday_crops.py) and what training does to them.

A detector box is never quite the labelled one and a webcam picture is small, soft, dark and noisy, so training
moves the box and spoils the crop the same way. Scoring uses the labelled box, padded like the live app does it.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

GREY = (124, 116, 104)                       # RGB, as in vision/object_classifier.square_crop


def square(crop):
    """The whole crop, centred on a grey square."""
    h, w = crop.shape[:2]
    side = max(h, w)
    out = np.full((side, side, 3), GREY, np.uint8)
    y, x = (side - h) // 2, (side - w) // 2
    out[y:y + h, x:x + w] = crop
    return out


def in_context(picture, box, around=1.25, dim=.45):
    """The square around a box with what is really there; everything outside the box is darker, so the network can tell
    which object is meant. Beyond the picture's edge: grey. picture may be the whole frame or a cut-out of it."""
    h, w = picture.shape[:2]
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    side = max(int(round(max(x1 - x0, y1 - y0) * around)), 8)
    left, top = (x0 + x1 - side) // 2, (y0 + y1 - side) // 2
    a, b, c, d = max(0, left), max(0, top), min(w, left + side), min(h, top + side)
    if c <= a or d <= b:
        return np.full((side, side, 3), np.uint8(np.array(GREY) * dim), np.uint8)
    out = cv2.LUT(picture[b:d, a:c], (np.arange(256) * dim).astype(np.uint8))        # a table: this runs on every live frame
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    out[y0 - b:y1 - b, x0 - a:x1 - a] = picture[y0:y1, x0:x1]
    if (c - a, d - b) != (side, side):
        out = cv2.copyMakeBorder(out, b - top, top + side - d, a - left, left + side - c, cv2.BORDER_CONSTANT,
                                 value=[int(v * dim) for v in GREY])
    return out


def _resize(image, size):
    shrink = size < max(image.shape[:2])
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR)


class AsTrained:
    """A square picture -> uint8 tensor of the network's size, resized as in training (the network's own first step
    brings it to its number range on the GPU)."""
    def __init__(self, size):
        self.size = size

    def __call__(self, picture):
        return torch.from_numpy(np.ascontiguousarray(_resize(square(np.asarray(picture)), self.size))).permute(2, 0, 1)


def moved_box(box, width, height, rng):
    """The labelled box, each side moved in by up to 8% or out by up to 20% of the longer side."""
    x0, y0, x1, y1 = box
    move = np.clip(rng.normal(.03, .06, 4), -.08, .2) * max(x1 - x0, y1 - y0)
    x0, y0, x1, y1 = x0 - move[0], y0 - move[1], x1 + move[2], y1 + move[3]
    x0, y0 = int(np.clip(x0, 0, width - 5)), int(np.clip(y0, 0, height - 5))
    return x0, y0, int(np.clip(np.ceil(x1), x0 + 4, width)), int(np.clip(np.ceil(y1), y0 + 4, height))


def placed_view(crop, box, size, rng, context=False):
    """Only what must happen before the picture has its final size; webcam_batch does the rest on the GPU."""
    h, w = crop.shape[:2]
    x0, y0, x1, y1 = moved_box(box, w, h, rng)
    view = in_context(crop, (x0, y0, x1, y1), dim=rng.uniform(.35, .55)) if context else crop[y0:y1, x0:x1]
    view = np.rot90(view, int(rng.integers(0, 4))) if rng.random() < .6 else view
    view = _resize(np.ascontiguousarray(view) if context else square(np.ascontiguousarray(view)), size)
    if rng.random() < .3:
        view = cv2.imdecode(cv2.imencode('.jpg', view, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(20, 80))])[1], 1)
    return view


def webcam_batch(x):
    """Small, soft, dark, noisy, partly covered: each some of the time, for a whole batch on its device. x: float 0..1, (n, 3, s, s), RGB."""
    n, _, s, _ = x.shape
    u = lambda lo=0., hi=1.: torch.empty(n, 1, 1, 1, device=x.device).uniform_(lo, hi)
    chance = lambda p: u() < p
    grey = x.new_tensor(GREY).view(1, 3, 1, 1) / 255
    x = torch.where(chance(.5), x.flip(3), x)
    # small turn, change of size and shift
    turn, zoom = u(-.55, .55) * chance(.4), torch.where(chance(.4), u(.9, 1.25), torch.ones_like(u()))
    a = torch.cat([torch.cos(turn) * zoom, -torch.sin(turn) * zoom, u(-.08, .08), torch.sin(turn) * zoom, torch.cos(turn) * zoom,
                   u(-.08, .08)], 1).view(n, 2, 3)
    x = F.grid_sample(x - grey, F.affine_grid(a, x.shape, align_corners=False), align_corners=False) + grey
    # something in front of part of it
    grid = (torch.arange(s, device=x.device) + .5) / s
    cy, cx, hh, hw = u(), u(), u(.05, .17), u(.05, .17)
    cover = ((grid.view(1, 1, s, 1) - cy).abs() < hh) & ((grid.view(1, 1, 1, s) - cx).abs() < hw) & chance(.3)
    x = torch.where(cover, torch.rand(n, 3, 1, 1, device=x.device), x)
    # few pixels: shrink and enlarge again
    small = torch.randint(0, 12, (n,), device=x.device)
    parts = x.clone()
    for i, side in enumerate((28, 40, 56, 80, 112, 160)):
        rows = (small == i).nonzero()[:, 0]
        if len(rows):
            parts[rows] = F.interpolate(F.interpolate(x[rows], (side, side), mode='area'), (s, s), mode='bilinear', align_corners=False)
    x = parts
    # out of focus or moving: one blur kernel for each picture
    k = torch.arange(-6, 7, device=x.device, dtype=x.dtype)
    yy, xx = k.view(1, 13, 1), k.view(1, 1, 13)
    angle, long = u(0, 3.1416)[:, 0], u(.8, 4.)[:, 0]
    wide = torch.where(chance(.5)[:, 0], long, torch.full_like(long, .45))
    along, across = xx * angle.cos() + yy * angle.sin(), -xx * angle.sin() + yy * angle.cos()
    kernel = torch.exp(-.5 * ((along / long) ** 2 + (across / wide) ** 2))
    kernel = kernel / kernel.sum((1, 2), keepdim=True)
    soft = F.conv2d(F.pad(x, (6,) * 4, mode='replicate').reshape(1, n * 3, s + 12, s + 12),
                    kernel.repeat_interleave(3, 0).unsqueeze(1), groups=n * 3).view_as(x)
    x = torch.where(chance(.25), soft, x)
    # contrast, colour strength, colour cast, brightness; a dim room; noise
    level = x.mean((1, 2, 3), keepdim=True)
    y = (x - level) * u(.65, 1.35) + level
    m = y.mean(1, keepdim=True)
    y = (m + (y - m) * u(.4, 1.4)) * torch.empty(n, 3, 1, 1, device=x.device).uniform_(.9, 1.1) * u(.7, 1.3)
    x = torch.where(chance(.8), y, x).clamp(0, 1)
    x = torch.where(chance(.25), x.clamp(min=1e-4) ** u(1.1, 1.8) * u(.4, .95), x)
    x = torch.where(chance(.3), x + torch.randn_like(x) * u(.008, .063), x)
    return x.clamp(0, 1)


def labelled_view(crop, box, size, context=False):
    if context:
        return _resize(in_context(crop, box), size)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    return _resize(square(crop[max(0, y0):max(y1, y0 + 4), max(0, x0):max(x1, x0 + 4)]), size)


class EverydayCrops(Dataset):
    """rows: of crops.csv. train: move and turn the crop; webcam_batch does the rest on
    the GPU. context: show what is around the box (in_context). Gives RGB uint8 pictures (3, size, size) and the class number."""

    def __init__(self, rows: pd.DataFrame, folder, classes, size=224, train=False, context=False):
        self.file = str(Path(folder) / 'crops.bin')
        self.at, self.bytes = rows['at'].to_numpy(), rows['size'].to_numpy()
        self.boxes = rows[['bx0', 'by0', 'bx1', 'by1']].to_numpy(np.float32)
        number = {c: i for i, c in enumerate(classes)}
        self.targets = rows['object'].map(number).to_numpy()
        self.size, self.train, self.context, self._data = size, train, context, None

    def __len__(self):
        return len(self.at)

    def crop(self, i):
        if self._data is None:
            self._data = np.memmap(self.file, np.uint8, 'r')
        data = self._data[self.at[i]:self.at[i] + self.bytes[i]]
        return cv2.cvtColor(cv2.imdecode(np.asarray(data), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    def __getitem__(self, i):
        crop = self.crop(i)
        if self.train:
            view = placed_view(crop, self.boxes[i], self.size, np.random.default_rng(torch.randint(2 ** 62, ()).item()), self.context)
        else:
            view = labelled_view(crop, self.boxes[i], self.size, self.context)
        return torch.from_numpy(np.ascontiguousarray(view)).permute(2, 0, 1), int(self.targets[i])


class WholePictures(Dataset):
    """ChildSUn: 224x224 pictures of one object, already augmented five times by its authors."""

    def __init__(self, paths, targets, size=224, train=False):
        self.paths, self.targets, self.size, self.train = [str(p) for p in paths], np.asarray(targets), size, train

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        image = cv2.cvtColor(cv2.imdecode(np.fromfile(self.paths[i], np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        if self.train:
            rng = np.random.default_rng(torch.randint(2 ** 62, ()).item())
            h, w = image.shape[:2]
            a = np.sqrt(rng.uniform(.6, 1))
            ch, cw = int(h * a), int(w * a)
            y, x = rng.integers(0, h - ch + 1), rng.integers(0, w - cw + 1)
            image = image[y:y + ch, x:x + cw]
            image = _resize(square(np.ascontiguousarray(image[:, ::-1] if rng.random() < .5 else image)), self.size)
        else:
            image = _resize(square(image), self.size)
        return torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1), int(self.targets[i])
