"""Run the whole app on Charades clips of people moving and holding things; count when it alerts.

Only numbers are written (one JSON line per clip), never a frame. People are split by subject id, so nobody in the
"dev" part appears in the "test" part. Choose settings on dev only.

    python scripts/evaluate_motion.py --part dev --videos 100 --out outputs/motion/base.jsonl
"""
import argparse
import hashlib
import json
import logging
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from childsafe.config import live_checkpoint, load_config
from childsafe.pipeline import FramePipeline
from childsafe.vision.object_classifier import ObjectClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/raw/charades"
TARGETS = {"medicine": {"c129"}, "eat": {"c065", "c156"}, "drink": {"c106"},
           "hand_near_face": {"c019", "c144", "c153"}, "hold": None}


def part_of(subject):
    """60 % train, 20 % dev, 20 % test, decided by the person."""
    n = int(hashlib.sha256(subject.encode()).hexdigest(), 16) % 10
    return "train" if n < 6 else "dev" if n < 8 else "test"


def spans(row):
    out = []
    for action in filter(None, row["actions"].split(";")):
        name, start, end = action.split()
        out.append((name, float(start), float(end)))
    return out


def window(row, seconds):
    """The stretch to play: around the action the clip was chosen for, else the middle of the clip."""
    wanted = TARGETS[row["group"]]
    hit = next((s for s in spans(row) if wanted and s[0] in wanted), None)
    centre = (hit[1] + hit[2]) / 2 if hit else row["length"] / 2
    start = max(0., min(centre - seconds / 2, row["length"] - seconds))
    return start, start + seconds


def play(pipe, path, row, seconds, fps, clock):
    start, end = window(row, seconds)
    capture = cv2.VideoCapture(str(path))
    capture.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 30.
    pipe.reset()
    frames, due, n = [], 0., 0
    while True:
        ok = capture.grab()
        now = n / source_fps
        n += 1
        if not ok or now > end - start:
            break
        if now + 1e-6 < due:
            continue
        due += 1 / fps
        ok, image = capture.retrieve()
        if not ok:
            break
        began = time.perf_counter()
        _, _, result = pipe.process(image[:, :, ::-1].copy(), clock + now)
        spent = (time.perf_counter() - began) * 1000
        features = {f["person_id"]: f for f in result["feature_rows"]}
        people = []
        for person in result["persons"]:
            f = features.get(person["person_id"], {})
            people.append(dict(id=person["person_id"], level=int(person.get("raw_level", person["level"])),
                               age=person.get("age_group"), near=bool(person.get("near")),
                               mouth=bool(f.get("mouth_visible")), object=f.get("object_label") or "",
                               reason=str(person.get("reason") or "") if person["level"] else "",
                               sharp=f.get("held_sharp_label") or "",
                               sharp_conf=round(float(f.get("held_sharp_conf") or 0), 2) if f.get("held_sharp_label") else 0))
        frames.append(dict(t=round(start + now, 2), ms=round(spent, 1), people=people))
    capture.release()
    return frames


def shown_level(person):
    """'food near mouth' is the app's quiet "eating" note, not a warning."""
    return 0 if person.get("reason") == "food near mouth" else person["level"]


def summary(lines):
    table = defaultdict(lambda: Counter())
    named = Counter()
    ms = []
    for line in lines:
        c = table[line["group"]]
        frames = line["frames"]
        if not frames:
            continue
        c["clips"] += 1
        c["seconds"] += line["seconds"]
        worst, before = 0, 0
        for frame in frames:
            ms.append(frame["ms"])
            top = max(frame["people"], key=shown_level, default=None)
            level = shown_level(top) if top else 0
            c["frames"] += 1
            c["person"] += bool(frame["people"])
            c["mouth"] += any(p["mouth"] for p in frame["people"])
            if level > before:
                c["alerts"] += 1
                named[f"{line['group']} {level} {top['object'] or '?'}: {top.get('reason', '')}"] += 1
            before, worst = level, max(worst, level)
        c["yellow_clips"] += worst == 1
        c["red_clips"] += worst == 2
    for group, c in table.items():
        print(f"{group:15} clips {c['clips']:4} yellow {c['yellow_clips'] / c['clips']:.0%} red {c['red_clips'] / c['clips']:.0%}"
              f" | alerts a minute {c['alerts'] / c['seconds'] * 60:.2f} | person {c['person'] / c['frames']:.0%}"
              f" mouth {c['mouth'] / c['frames']:.0%}")
    print("alerts by object and reason:", named.most_common(25))
    if ms:
        print(f"{np.median(ms):.0f} ms a frame, p90 {np.percentile(ms, 90):.0f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--part", choices=("train", "dev", "test"), default="dev")
    parser.add_argument("--videos", type=int, default=100)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--fps", type=float, default=6)
    parser.add_argument("--limit-minutes", type=float, default=30)
    parser.add_argument("--original", action="store_true", help="use the original-size files")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override a setting")
    args = parser.parse_args()

    cfg = load_config()
    for item in args.set:
        key, value = item.split("=", 1)
        *path, last = key.split(".")
        place = cfg
        for step in path:
            place = place[step]
        place[last] = yaml.safe_load(value)
    chosen = json.loads((DATA / ("chosen_original.json" if args.original else "chosen.json")).read_text(encoding="utf8"))
    refused = DATA / "refused.json"
    refused = set(json.loads(refused.read_text(encoding="utf8"))) if refused.exists() else set()
    by_group = defaultdict(list)
    for video in sorted(chosen, key=lambda v: hashlib.sha256(v.encode()).hexdigest()):
        if part_of(chosen[video]["subject"]) == args.part and video not in refused:
            by_group[chosen[video]["group"]].append(video)
    turns = [[v for v in by_group[g]] for g in TARGETS]
    jobs = [group[i] for i in range(max(map(len, turns))) for group in turns if i < len(group)][:args.videos]

    loading = time.time()
    logging.getLogger("ultralytics").setLevel(logging.ERROR)
    pipe = FramePipeline(cfg, None, classifier=ObjectClassifier(str(live_checkpoint())))
    pipe.warm_up()
    print(f"models loaded in {time.time() - loading:.0f} s", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    lines, began, clock = [], time.time(), 0.
    with args.out.open("w", encoding="utf8") as out:
        for video in jobs:
            if time.time() - began > args.limit_minutes * 60:
                print("time limit reached; the rest was not run")
                break
            clock += args.seconds + 30
            row = chosen[video]
            frames = play(pipe, DATA / ("original" if args.original else "videos") / f"{video}.mp4", row, args.seconds, args.fps, clock)
            line = dict(video=video, group=row["group"], subject=row["subject"],
                        seconds=len(frames) / args.fps, frames=frames)
            out.write(json.dumps(line) + "\n")
            out.flush()
            lines.append(line)
    print(f"{args.part}: {len(lines)} of {len(jobs)} clips, {len({x['subject'] for x in lines})} people,"
          f" {time.time() - began:.0f} s")
    summary(lines)


if __name__ == "__main__":
    main()
