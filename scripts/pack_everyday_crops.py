"""Cut the chosen objects out of the everyday pictures and pack them into one file for training and scoring.

    python scripts/pack_everyday_crops.py

Each crop is the square around the labelled box, 1.6 times its longer side (cut off at the picture's edge), so training
can move the box the way a detector would and can show what is around the object. Writes crops.bin (JPEG bytes one
after another) and crops.csv to data/external/everyday, or to --out.
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'data/external/everyday'
AROUND, LONG = 1.6, 240            # side of the square in longer box sides; longer box side after shrinking, pixels


def cut(job):
    import cv2
    cv2.setNumThreads(1)
    image, rows = job
    path = OUT / 'pictures' / (image + '.jpg')
    if not path.is_file():
        return []
    picture = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    if picture is None:
        return []
    h, w = picture.shape[:2]
    out = []
    for index, x0, y0, x1, y1 in rows:
        x0, y0, x1, y1 = max(0, x0 * w), max(0, y0 * h), min(w, x1 * w), min(h, y1 * h)
        long = max(x1 - x0, y1 - y0)
        if long < 16 or min(x1 - x0, y1 - y0) < 4:
            continue
        x, y, half = (x0 + x1) / 2, (y0 + y1) / 2, long * AROUND / 2
        a, b, c, d = int(max(0, x - half)), int(max(0, y - half)), int(min(w, np.ceil(x + half))), int(min(h, np.ceil(y + half)))
        crop, scale = picture[b:d, a:c], min(1., LONG / long)
        if scale < 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ok, data = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if ok:
            out.append((index, data.tobytes(), *[round(v * scale, 1) for v in (x0 - a, y0 - b, x1 - a, y1 - b)], round(long, 1)))
    return out


def main():
    out = Path(sys.argv[sys.argv.index('--out') + 1]) if '--out' in sys.argv else OUT
    out.mkdir(parents=True, exist_ok=True)
    boxes = pd.read_csv(OUT / 'boxes.csv')
    jobs = [(image, list(g[['x0', 'y0', 'x1', 'y1']].itertuples(name=None))) for image, g in boxes.groupby('image', sort=False)]
    rows, at = [], 0
    with ProcessPoolExecutor(5) as pool, open(out / 'crops.bin', 'wb') as f:
        for found in pool.map(cut, jobs, chunksize=32):
            for index, data, *place in found:
                f.write(data)
                rows.append((index, at, len(data), *place))
                at += len(data)
    d = pd.DataFrame(rows, columns='row at size bx0 by0 bx1 by1 pixels'.split()).set_index('row')
    d = boxes[['part', 'image', 'object', 'name', 'author']].join(d, how='inner')
    d.to_csv(out / 'crops.csv', index=False)
    print(len(d), 'crops from', d.image.nunique(), 'pictures,', at >> 20, 'MB;', len(boxes) - len(d), 'boxes without a crop')


if __name__ == '__main__':
    main()
