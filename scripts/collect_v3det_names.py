"""Collect in-context object crops from V3Det for names still missing in data/external/everyday/names.

    python scripts/collect_v3det_names.py --annotations /path/to/v3det_2023_v1_train.json
    python scripts/collect_v3det_names.py --download-annotations --merge-into data/external/everyday/names_v3det

Finds which names in configs/ten_vat.txt have fewer than --min-existing crops in the base
names folder, maps V3Det categories through configs/ten_vat_khop.txt (`ours()`), drops any
image annotated with a human/child category, downloads only the matched Flickr/V3Det URLs,
and packs crops into the exact `crops.bin` + `rows.pkl` format read by scripts/train_names.py.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import time
import urllib.request

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from childsafe.data.name_map import ours, plain
from childsafe.vision.vocabulary import read as read_vocabulary

DATA = ROOT / 'data/external/everyday'
V3DET_REPO = 'yhcao/V3Det_Backup'
V3DET_TRAIN_FILE = 'v3det_2023_v1_train.json'
V3DET_SOURCES = (
    ('yhcao/V3Det_Backup', 'v3det_2023_v1_train.json'),
    ('myownskyW7/V3Det', 'annotations/v3det_2023_v1_train.json'),
    ('myownskyW7/V3Det', 'v3det_2023_v1_train.json'),
)
PERSON_TOKENS = frozenset({
    'person', 'human', 'people', 'child', 'children', 'kid', 'boy', 'girl',
    'baby', 'infant', 'toddler', 'man', 'woman', 'teenager', 'face', 'human face',
})


def missing_names(existing_rows: Path | None, min_existing: int = 10) -> set[str]:
    """Names from configs/ten_vat.txt that have fewer than `min_existing` training images."""
    all_names = set(read_vocabulary())
    if existing_rows is None or not existing_rows.is_file():
        return all_names
    rows = pd.read_pickle(existing_rows)
    if 'c' not in rows.columns or not len(rows):
        return all_names
    counts = rows.groupby('c').size()
    enough = set(counts[counts >= min_existing].index)
    return all_names - enough


def is_person_category(name: str) -> bool:
    cleaned = plain(name)
    if cleaned in PERSON_TOKENS:
        return True
    tokens = set(cleaned.split())
    return bool(tokens & {'child', 'children', 'baby', 'infant', 'toddler', 'boy', 'girl', 'kid'})


def select_v3det_boxes(annotation_json: dict, wanted: set[str], *, per_name: int = 200,
                       per_image: int = 3, seed: int = 0) -> pd.DataFrame:
    """Select V3Det train boxes whose mapped name is in `wanted`, excluding images with people/children."""
    categories = {int(c['id']): str(c['name']) for c in annotation_json.get('categories', [])}
    person_cat_ids = {cid for cid, cname in categories.items() if is_person_category(cname)}
    wanted_cat_to_ours = {}
    for cid, cname in categories.items():
        mapped = ours(cname)
        if mapped in wanted:
            wanted_cat_to_ours[cid] = (cname, mapped)

    annotations = annotation_json.get('annotations', [])
    blocked_images = {int(a['image_id']) for a in annotations if int(a['category_id']) in person_cat_ids}
    images = {int(im['id']): im for im in annotation_json.get('images', []) if int(im['id']) not in blocked_images}

    rows = []
    for ann in annotations:
        cid = int(ann['category_id'])
        if cid not in wanted_cat_to_ours:
            continue
        img_id = int(ann['image_id'])
        im = images.get(img_id)
        if im is None or ann.get('iscrowd', 0):
            continue
        w, h = float(im.get('width', 0) or 0), float(im.get('height', 0) or 0)
        bx, by, bw, bh = (float(v) for v in ann['bbox'])
        if w <= 0 or h <= 0 or bw <= 0 or bh <= 0:
            continue
        url = im.get('coco_url') or im.get('flickr_url') or im.get('url') or ''
        if not url:
            continue
        raw_name, our_name = wanted_cat_to_ours[cid]
        rows.append(dict(
            image=f'v3det_{img_id}',
            url=str(url),
            name=raw_name,
            c=our_name,
            x0=max(0., bx / w),
            y0=max(0., by / h),
            x1=min(1., (bx + bw) / w),
            y1=min(1., (by + bh) / h),
        ))
    if not rows:
        return pd.DataFrame(columns=['image', 'url', 'name', 'c', 'x0', 'y0', 'x1', 'y1'])
    df = pd.DataFrame(rows).sample(frac=1, random_state=seed)
    df = df[df.groupby(['image', 'c']).cumcount() < per_image]
    df = df[df.groupby('c').cumcount() < per_name].reset_index(drop=True)
    return df


def cut_from_image(picture: np.ndarray, boxes: np.ndarray, *, around: float = .65,
                   longest: int = 320, smallest: int = 32):
    """Cut in-context JPEG crops matching scripts/collect_names.py."""
    h, w = picture.shape[:2]
    out = []
    for box in boxes:
        box = np.float32(box) * np.float32([w, h, w, h])
        side = max(box[2] - box[0], box[3] - box[1])
        if side < smallest or min(box[2] - box[0], box[3] - box[1]) < 6:
            out.append(None)
            continue
        pad = around * side + 8
        x0, y0, x1, y1 = (int(v) for v in (
            max(0, box[0] - pad), max(0, box[1] - pad), min(w, box[2] + pad), min(h, box[3] + pad),
        ))
        crop, rel = picture[y0:y1, x0:x1], box - np.float32([x0, y0, x0, y0])
        scale = min(1., longest / max(crop.shape[:2]))
        if scale < 1:
            crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            rel = rel * scale
        ok, buf = cv2.imencode('.jpg', crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        out.append((buf.tobytes(), rel, float(side)) if ok else None)
    return out


def fetch_image(url: str, cache_path: Path, timeout: float = 15.) -> np.ndarray | None:
    if cache_path.is_file():
        return cv2.imread(str(cache_path))
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={'User-Agent': 'ChildSafe-Research/1.0'})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read()
        arr = np.frombuffer(raw, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        cache_path.write_bytes(raw)
        return img
    except Exception:
        return None


def pack_crops(df: pd.DataFrame, out_dir: Path, cache_dir: Path, *, workers: int = 8,
               image_loader=None) -> pd.DataFrame:
    """Download matched V3Det images and pack in-context crops into crops.bin + rows.pkl."""
    out_dir.mkdir(parents=True, exist_ok=True)
    loader = image_loader or (lambda image_id, url: fetch_image(url, cache_dir / f'{image_id}.jpg'))
    cv2.setNumThreads(1)
    groups = list(df.groupby('image'))
    at, packed_rows = 0, []

    def work(item):
        image_id, group = item
        img = loader(image_id, group['url'].iloc[0])
        if img is None:
            return group.index, [None] * len(group)
        return group.index, cut_from_image(img, group[['x0', 'y0', 'x1', 'y1']].to_numpy())

    with open(out_dir / 'crops.bin', 'wb') as fh, ThreadPoolExecutor(workers) as pool:
        for indices, results in pool.map(work, groups):
            for idx, one in zip(indices, results):
                if one is None:
                    continue
                jpeg, rel, side = one
                fh.write(jpeg)
                packed_rows.append((idx, at, len(jpeg), *rel.tolist(), side))
                at += len(jpeg)
    meta = pd.DataFrame(packed_rows, columns=['row', 'at', 'size', 'bx0', 'by0', 'bx1', 'by1', 'pixels']).set_index('row')
    joined = df.drop(columns=['url'], errors='ignore').join(meta, how='inner').reset_index(drop=True)
    joined.to_pickle(out_dir / 'rows.pkl')
    return joined


def merge_name_stores(base_dir: Path, extra_dir: Path, merged_dir: Path) -> pd.DataFrame:
    """Combine base `crops.bin`+`rows.pkl` with extra V3Det crops without modifying the base store."""
    merged_dir.mkdir(parents=True, exist_ok=True)
    base_rows = pd.read_pickle(base_dir / 'rows.pkl').copy()
    extra_rows = pd.read_pickle(extra_dir / 'rows.pkl').copy()
    base_bin, extra_bin = base_dir / 'crops.bin', extra_dir / 'crops.bin'
    offset = base_bin.stat().st_size
    with open(merged_dir / 'crops.bin', 'wb') as out_fh:
        for src in (base_bin, extra_bin):
            with open(src, 'rb') as in_fh:
                shutil.copyfileobj(in_fh, out_fh, length=8 * 1024 * 1024)
    extra_rows['at'] = extra_rows['at'] + offset
    merged = pd.concat([base_rows, extra_rows], ignore_index=True)
    merged.to_pickle(merged_dir / 'rows.pkl')
    return merged


def download_v3det_annotations(target_dir: Path) -> Path:
    from huggingface_hub import hf_hub_download
    target_dir.mkdir(parents=True, exist_ok=True)
    last_err = None
    for repo_id, filename in V3DET_SOURCES:
        try:
            path = hf_hub_download(repo_id=repo_id, filename=filename, repo_type='dataset', local_dir=str(target_dir))
            return Path(path)
        except Exception as exc:
            last_err = exc
    raise last_err


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--annotations', type=Path, help='path to v3det_2023_v1_train.json')
    ap.add_argument('--download-annotations', action='store_true', help='fetch annotations from Hugging Face myownskyW7/V3Det')
    ap.add_argument('--base-names', type=Path, default=DATA / 'names', help='existing names folder from collect_names.py')
    ap.add_argument('--out', type=Path, default=DATA / 'v3det_names')
    ap.add_argument('--cache', type=Path, default=ROOT / 'data/external/v3det/pictures')
    ap.add_argument('--merge-into', type=Path, help='optional output folder combining --base-names and --out')
    ap.add_argument('--min-existing', type=int, default=10)
    ap.add_argument('--per-name', type=int, default=200)
    ap.add_argument('--per-picture', type=int, default=3)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--plan-only', action='store_true', help='only print matched missing names and counts')
    a = ap.parse_args()

    ann_path = a.annotations
    if ann_path is None:
        if not a.download_annotations:
            ap.error('pass --annotations PATH or --download-annotations')
        ann_path = download_v3det_annotations(ROOT / 'data/external/v3det')

    wanted = missing_names(a.base_names / 'rows.pkl' if a.base_names else None, a.min_existing)
    began = time.time()
    data = json.loads(Path(ann_path).read_text(encoding='utf-8'))
    df = select_v3det_boxes(data, wanted, per_name=a.per_name, per_image=a.per_picture)
    print(f'Missing names (<{a.min_existing} imgs): {len(wanted)}; V3Det matched {df.c.nunique()} names, '
          f'{len(df)} boxes in {df.image.nunique()} images ({time.time() - began:.1f}s)')
    if len(df):
        print('Top matched names:', df.c.value_counts().head(20).to_dict())
    if a.plan_only or not len(df):
        return
    packed = pack_crops(df, a.out, a.cache, workers=a.workers)
    print(f'Packed {len(packed)} crops across {packed.c.nunique()} V3Det names into {a.out}')
    if a.merge_into and (a.base_names / 'rows.pkl').is_file():
        merged = merge_name_stores(a.base_names, a.out, a.merge_into)
        print(f'Merged store at {a.merge_into}: {len(merged)} crops across {merged.c.nunique()} names')


if __name__ == '__main__':
    main()
