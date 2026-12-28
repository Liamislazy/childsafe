"""Fetch a chosen part of the Charades videos (Allen AI, non-commercial licence, no redistribution).

The full archive is 16 GB. The server allows partial reads, so only the chosen videos are fetched, each checked
against the CRC in the archive. The files stay in data/raw/charades (git-ignored) and must not be uploaded anywhere.

Left out before download: videos whose text mentions a child, and videos of people dressing or undressing.
The text filter cannot prove that no child is visible; the files still need screening on this computer.

    python scripts/fetch_charades.py --max-videos 1500 --max-gb 2.6
    python scripts/fetch_charades.py --original --max-gb 2.5

The "480" videos are 480 pixels on their LONG side, so most faces in them are too small. --original fetches the
original-size files of the videos listed in original_ids.json (a face of 30 px or more in the small copy, and an
original at least 1.3 times as heavy).
"""
import argparse
import csv
import io
import json
import random
import re
import shutil
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

URL = "https://ai2-public-datasets.s3-us-west-2.amazonaws.com/charades/Charades_v1_480.zip"
ROOT = Path(__file__).resolve().parents[1] / "data/raw/charades"
CHILD = re.compile(r"\b(child\w*|kids?|bab(y|ies)|toddler\w*|infants?|sons?|daughters?|boys?|girls?|teen\w*"
                   r"|student\w*|school\w*)\b", re.I)
PRIVATE = {"c148", "c155"}  # dressing, undressing
# Group -> action classes, share of the videos. Earlier groups are filled first.
GROUPS = {
    "medicine": ({"c128", "c129"}, .20),
    "eat": ({"c065", "c156"}, .20),
    "drink": ({"c106"}, .15),
    "hand_near_face": ({"c019", "c144", "c153"}, .20),
    "hold": ({"c000", "c015", "c016", "c026", "c033", "c040", "c053", "c061", "c067", "c084", "c093", "c107",
              "c115", "c118"}, .25),
}


def get(start, end, tries=4):
    for attempt in range(tries):
        try:
            request = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end}"})
            with urllib.request.urlopen(request, timeout=60) as reply:
                if reply.status != 206:
                    raise OSError(f"server ignored the range (status {reply.status})")
                data = reply.read()
            if len(data) != end - start + 1:
                raise OSError("short read")
            return data
        except OSError:
            if attempt == tries - 1:
                raise
            time.sleep(2 ** attempt)


class Remote(io.RawIOBase):
    """Just enough of a file for zipfile to read the archive's table of contents."""

    def __init__(self):
        request = urllib.request.Request(URL, method="HEAD")
        with urllib.request.urlopen(request, timeout=30) as reply:
            self.size = int(reply.headers["Content-Length"])
        self.at = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.at

    def seek(self, offset, whence=0):
        self.at = offset + (0, self.at, self.size)[whence]
        return self.at

    def read(self, n=-1):
        end = self.size if n is None or n < 0 else min(self.size, self.at + n)
        data = get(self.at, end - 1) if end > self.at else b""
        self.at = end
        return data


def read_labels():
    folder = ROOT / "labels/Charades"
    rows = []
    for part in ("train", "test"):
        with open(folder / f"Charades_v1_{part}.csv", encoding="utf8") as f:
            rows += csv.DictReader(f)
    return rows


def choose(rows, count):
    def classes(row):
        return {a.split()[0] for a in row["actions"].split(";") if a}
    usable = [r for r in rows if not CHILD.search(r["script"] + " " + r["descriptions"])
              and not classes(r) & PRIVATE]
    random.Random(0).shuffle(usable)
    picked = {}
    for group, (wanted, share) in GROUPS.items():
        fits = [r for r in usable if r["id"] not in picked and classes(r) & wanted]
        for r in fits[:round(count * share)]:
            picked[r["id"]] = {"group": group, "subject": r["subject"], "scene": r["scene"],
                               "length": float(r["length"]), "actions": r["actions"]}
    return picked


def fetch(info, target):
    if target.exists() and target.stat().st_size == info.file_size:
        return 0
    head = get(info.header_offset, info.header_offset + 29)
    if head[:4] != b"PK\x03\x04":
        raise ValueError("not a zip entry")
    begin = info.header_offset + 30 + int.from_bytes(head[26:28], "little") + int.from_bytes(head[28:30], "little")
    data = get(begin, begin + info.compress_size - 1)
    if info.compress_type == zipfile.ZIP_DEFLATED:
        data = zlib.decompress(data, -15)
    elif info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"compression {info.compress_type}")
    if zlib.crc32(data) != info.CRC:
        raise ValueError("wrong checksum")
    part = target.with_suffix(".part")
    part.write_bytes(data)
    part.replace(target)
    return len(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--max-videos", type=int, default=1500)
    parser.add_argument("--max-gb", type=float, default=2.6)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--dry-run", action="store_true", help="only say what would be fetched")
    parser.add_argument("--original", action="store_true", help="original-size files of original_ids.json")
    args = parser.parse_args()

    global URL
    if args.original:
        URL = URL.replace("_480", "")
    picked = choose(read_labels(), args.max_videos)
    with zipfile.ZipFile(Remote()) as archive:
        entries = {Path(i.filename).stem: i for i in archive.infolist() if i.filename.endswith(".mp4")}
    order = [v for v in picked if v in entries]
    random.Random(1).shuffle(order)  # a size limit then cuts every group alike
    if args.original:
        wanted = set(json.loads((ROOT / "original_ids.json").read_text(encoding="utf8")))
        order = [v for v in order if v in wanted]
    keep, total = [], 0
    for v in order:
        if total + entries[v].file_size > args.max_gb * 1e9:
            break
        keep.append(v)
        total += entries[v].file_size
    counts = {g: sum(picked[v]["group"] == g for v in keep) for g in GROUPS}
    print(f"{len(keep)} videos, {total / 1e9:.2f} GB, {len({picked[v]['subject'] for v in keep})} people, {counts}")
    if args.dry_run:
        return
    if shutil.disk_usage(ROOT).free < total + 10e9:
        raise SystemExit("less than 10 GB would stay free; stopping")
    folder = ROOT / ("original" if args.original else "videos")
    folder.mkdir(exist_ok=True)
    failed, began = [], time.time()

    def one(v):
        try:
            return v, fetch(entries[v], folder / f"{v}.mp4")
        except (OSError, ValueError, zlib.error) as error:
            failed.append(v)
            print("failed", v, error, flush=True)
            return v, 0

    with ThreadPoolExecutor(args.workers) as pool:
        for n, _ in enumerate(pool.map(one, keep), 1):
            if n % 100 == 0:
                print(f"{n}/{len(keep)} after {time.time() - began:.0f} s", flush=True)
    done = {v: picked[v] for v in keep if v not in failed}
    (ROOT / ("chosen_original.json" if args.original else "chosen.json")).write_text(json.dumps(done, indent=1), encoding="utf8")
    print(f"done: {len(done)} videos, {len(failed)} failed")


if __name__ == "__main__":
    main()
