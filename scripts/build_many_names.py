"""Fix the names in configs/ten_vat.txt into YOLOE, so that it runs as an ordinary YOLO network without a text encoder.

    python scripts/build_many_names.py --size s --clip <folder with the CLIP tokenizer package>

Needs data/external/yoloe/yoloe-26{s,m}-seg.pt and mobileclip2_b.ts (Ultralytics' release files; not downloaded here)
and the `clip` package (github.com/ultralytics/CLIP), which the app itself does not need: keep it in its own folder.
Run it again after every change to configs/ten_vat.txt; writes data/external/yoloe/names-{size}.pt.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--size', choices=['s', 'm'], default='s')
    ap.add_argument('--folder', type=Path, default=ROOT / 'data/external/yoloe')
    ap.add_argument('--clip', type=Path, help='folder that holds the clip package, if it is not installed')
    a = ap.parse_args()
    from childsafe.vision.vocabulary import read
    names = list(read())
    if a.clip:
        sys.path.append(str(a.clip.resolve()))
    folder = a.folder.resolve()
    missing = [f for f in (f'yoloe-26{a.size}-seg.pt', 'mobileclip2_b.ts') if not (folder / f).is_file()]
    if missing:
        sys.exit(f'missing in {folder}: {", ".join(missing)}')
    os.chdir(folder)                               # Ultralytics looks for mobileclip2_b.ts in the current folder
    from ultralytics import YOLOE
    model = YOLOE(f'yoloe-26{a.size}-seg.pt')
    model.set_classes(names)
    out = folder / f'names-{a.size}.pt'
    model.save(str(out))
    if list(YOLOE(str(out)).names.values()) != names:
        sys.exit('the saved file does not hold the names of configs/ten_vat.txt')
    print(f'{out}: {len(names)} names, {out.stat().st_size >> 20} MB')


if __name__ == '__main__':
    main()
