"""Cut out labelled objects for the names in configs/ten_vat.txt from the everyday photos already on disk.

    python scripts/collect_names.py --out data/external/everyday/names

Reads the full COCO/LVIS and Open Images annotations of the pictures of the `train` part (scripts/build_everyday_set.py
left out pictures that may show children). No picture of the dev, test, coco or old parts is used. Writes crops.bin
(JPEG after JPEG) and rows.pkl (image, c = our name, at, size, box inside the crop).
"""
import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from childsafe.data.name_map import ours

DATA = ROOT / 'data/external'
EVERYDAY = DATA / 'everyday'


def labelled(images) -> pd.DataFrame:
    """Every box with a name of ours in these pictures: image, name, c, x0, y0, x1, y1 (fractions)."""
    lvis = pd.read_pickle(DATA / 'coco/lvis_train.pkl')
    lvis['image'] = 'coco_' + lvis.image_id.astype(str).str.zfill(12)
    lvis = lvis[lvis.image.isin(images) & (lvis.crowd == 0)]
    found = [pd.DataFrame(dict(image=lvis.image, name=lvis.label, x0=lvis.x / lvis.width, y0=lvis.y / lvis.height,
                               x1=(lvis.x + lvis.w) / lvis.width, y1=(lvis.y + lvis.h) / lvis.height))]
    meta = DATA / 'openimages/meta'
    words = pd.read_csv(meta / 'class-descriptions-boxable.csv', header=None, index_col=0)[1]
    ids = {i[3:] for i in images if i.startswith('oi_')}
    columns = ['ImageID', 'LabelName', 'XMin', 'XMax', 'YMin', 'YMax', 'IsGroupOf', 'IsDepiction']
    for part in pd.read_csv(meta / 'oidv6-train-annotations-bbox.csv', usecols=columns, chunksize=3_000_000):
        part = part[part.ImageID.isin(ids) & (part.IsGroupOf < 1) & (part.IsDepiction < 1)]
        found.append(pd.DataFrame(dict(image='oi_' + part.ImageID, name=part.LabelName.map(words), x0=part.XMin, y0=part.YMin,
                                       x1=part.XMax, y1=part.YMax)))
    rows = pd.concat(found, ignore_index=True)
    rows['c'] = rows.name.map({n: ours(n) for n in rows.name.unique()})
    return rows[rows.c.notna()]


def cut(image, boxes, around=.65, longest=320, smallest=32):
    """The objects of one picture with some of what is around them: (jpeg, box inside, longest side in pixels) or None."""
    picture = cv2.imread(str(EVERYDAY / 'pictures' / f'{image}.jpg'))
    if picture is None:
        return [None] * len(boxes)
    h, w = picture.shape[:2]
    out = []
    for box in boxes:
        box = np.float32(box) * np.float32([w, h, w, h])
        side = max(box[2] - box[0], box[3] - box[1])
        if side < smallest or min(box[2] - box[0], box[3] - box[1]) < 6:
            out.append(None)
            continue
        pad = around * side + 8
        x0, y0, x1, y1 = (int(v) for v in (max(0, box[0] - pad), max(0, box[1] - pad), min(w, box[2] + pad), min(h, box[3] + pad)))
        crop, box = picture[y0:y1, x0:x1], box - np.float32([x0, y0, x0, y0])
        scale = min(1., longest / max(crop.shape[:2]))
        if scale < 1:
            crop, box = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), box * scale
        out.append((cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes(), box, float(side)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', type=Path, default=EVERYDAY / 'names')
    ap.add_argument('--per-name', type=int, default=600)
    ap.add_argument('--per-picture', type=int, default=3)
    a = ap.parse_args()
    boxes = pd.read_csv(EVERYDAY / 'boxes.csv', usecols=['part', 'image'])
    kept_apart = set(boxes[boxes.part != 'train'].image)
    rows = labelled(set(boxes[boxes.part == 'train'].image) - kept_apart).sample(frac=1, random_state=0)
    rows = rows[rows.groupby(['image', 'c']).cumcount() < a.per_picture]
    rows = rows[rows.groupby('c').cumcount() < a.per_name].reset_index(drop=True)
    a.out.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    began, at, cuts, lines = time.time(), 0, list(rows.groupby('image')), []
    with open(a.out / 'crops.bin', 'wb') as file, ThreadPoolExecutor(4) as pool:
        for start in range(0, len(cuts), 256):
            part = cuts[start:start + 256]
            answers = pool.map(lambda g: cut(g[0], g[1][['x0', 'y0', 'x1', 'y1']].to_numpy()), part)
            for (image, group), answer in zip(part, answers):
                for index, one in zip(group.index, answer):
                    if one is not None:
                        file.write(one[0])
                        lines.append((index, at, len(one[0]), *one[1].tolist(), one[2]))
                        at += len(one[0])
    lines = pd.DataFrame(lines, columns=['row', 'at', 'size', 'bx0', 'by0', 'bx1', 'by1', 'pixels']).set_index('row')
    rows = rows.join(lines, how='inner').reset_index(drop=True)
    rows.to_pickle(a.out / 'rows.pkl')
    count = rows.groupby('c').image.nunique()
    print(f'{len(rows)} objects of {len(count)} names in {rows.image.nunique()} pictures, {at / 1e9:.1f} GB, {time.time() - began:.0f} s; '
          f'{(count >= 10).sum()} names with 10 pictures or more')


if __name__ == '__main__':
    main()
