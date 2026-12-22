"""Example photos of objects, for building and testing the object memory."""
from __future__ import annotations

import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from childsafe.vision.object_classifier import square_crop


def photo_crops(folder):
    """(square crop, whole photo, box, object name, photographer) for every object in the example photos.

    Either labels.csv (image,label,x0,y0,x1,y1,author; box as fractions of the photo) next to images/,
    or one sub-folder per object holding close-up photos of it."""
    folder = Path(folder)

    def read(path):
        image = Image.open(path)
        image.draft('RGB', (1000, 1000))
        return np.asarray(ImageOps.exif_transpose(image).convert('RGB'))

    def boxed(item):
        path, rows = item
        rgb = read(path)
        h, w = rgb.shape[:2]
        for r in rows:
            box = [int(float(r[k]) * (w if k[0] == 'x' else h)) for k in ('x0', 'y0', 'x1', 'y1')]
            if min(box[2] - box[0], box[3] - box[1]) > 8:            # the app skips smaller crops too
                yield rgb, box, r['label'], r.get('author', '')

    if (folder / 'labels.csv').is_file():
        rows = {}
        with open(folder / 'labels.csv', encoding='utf-8') as file:
            for r in csv.DictReader(file):
                rows.setdefault(r['image'], []).append(r)
        jobs = [(p, rows[p.stem]) for p in sorted((folder / 'images').glob('*.jpg')) if p.stem in rows]
        work = lambda job: [(square_crop(rgb, box), rgb, box, label, author) for rgb, box, label, author in boxed(job)]
    else:
        kinds = {'.jpg', '.jpeg', '.png', '.webp'}
        jobs = [(p, d.name) for d in sorted(folder.iterdir()) if d.is_dir()
                for p in sorted(d.iterdir()) if p.suffix.lower() in kinds]

        def work(job):
            rgb = read(job[0])
            box = [0, 0, rgb.shape[1], rgb.shape[0]]
            return [(square_crop(rgb, box), rgb, box, job[1], job[0].stem)]
    with ThreadPoolExecutor(6) as pool:
        for start in range(0, len(jobs), 24):              # whole photos are large: a few at a time
            for part in pool.map(work, jobs[start:start + 24]):
                yield from part
