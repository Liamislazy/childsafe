"""The list of object names (configs/ten_vat.txt): English name used by the networks, Vietnamese name shown, group."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from childsafe.config import ROOT

FILE = ROOT / 'configs' / 'ten_vat.txt'
# YOLO's COCO names that the list writes differently. The rules (configs/default.yaml) keep YOLO's spelling.
COCO_SPELLING = {'hair drier': 'hair dryer', 'couch': 'sofa', 'tv': 'television', 'dining table': 'table',
                 'sports ball': 'ball', 'mouse': 'computer mouse', 'remote': 'remote control', 'keyboard': 'computer keyboard'}


@lru_cache(maxsize=4)
def read(path=FILE) -> dict:
    """{English name: (Vietnamese name, group)} in the order of the file."""
    names, group = {}, ''
    for number, line in enumerate(Path(path).read_text(encoding='utf-8').splitlines(), 1):
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if line.startswith('[') and line.endswith(']'):
            group = line[1:-1].strip()
            continue
        english, found, vietnamese = (part.strip() for part in line.partition('='))
        if not (english and found and vietnamese):
            raise ValueError(f'{Path(path).name}, dòng {number}: cần "tên tiếng Anh = tên tiếng Việt", đang là "{line}"')
        if english in names:
            raise ValueError(f'{Path(path).name}, dòng {number}: "{english}" đã có ở trên')
        names[english] = (vietnamese, group)
    return names


def vietnamese(label: str) -> str:
    """The name to show. A name that is not in the list is shown as it is."""
    entry = read().get(COCO_SPELLING.get(label, label))
    return entry[0] if entry else label


def group(label: str) -> str:
    entry = read().get(COCO_SPELLING.get(label, label))
    return entry[1] if entry else ''
