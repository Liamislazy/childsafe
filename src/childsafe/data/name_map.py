"""From the names used in public photo sets to the names in configs/ten_vat.txt."""
from __future__ import annotations

import re
from functools import lru_cache

from childsafe.config import ROOT
from childsafe.vision.vocabulary import read

FILE = ROOT / 'configs' / 'ten_vat_khop.txt'


def plain(name: str) -> str:
    """'monitor_(computer_equipment) computer_monitor' -> 'monitor computer monitor'"""
    return re.sub(r'\s+', ' ', re.sub(r'_?\((.*?)\)', '', str(name)).replace('_', ' ')).strip().lower()


@lru_cache(maxsize=1)
def _file():
    known, pairs, alike = read(), {}, []
    for number, line in enumerate(FILE.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip() or line.startswith('#'):
            continue
        if line.startswith('='):
            alike.append(frozenset(n.strip() for n in line[1:].split(',')))
            missing = [n for n in alike[-1] if n not in known]
        else:
            name, _, ours = (part.strip() for part in line.partition('>'))
            pairs[name] = ours
            missing = [] if ours in known else [ours]
        if missing:
            raise ValueError(f'{FILE.name}, line {number}: not in ten_vat.txt: {missing}')
    return pairs, alike


def ours(name: str):
    """Our name for a dataset's name, or None."""
    name = plain(name)
    pairs = _file()[0]
    return pairs.get(name) or (name if name in read() else None)


def alike(a: str, b: str) -> bool:
    """The same name, or two a parent would not tell apart (cup and mug)."""
    return a == b or any(a in group and b in group for group in _file()[1])
