"""Teach a second branch of the crop classifier the names in configs/ten_vat.txt.

    python scripts/collect_names.py
    python scripts/train_names.py --checkpoint outputs/everyday/live_gpu/best.pt --out outputs/everyday/live_gpu/names.pt

The classifier's own layers stay as they are, so what it says about danger does not change: the branch copies the last
blocks, starts from what the trunk already computed and learns names only.

A small network learns more from a larger one that already knows the names than from the names alone (distillation):

    python scripts/train_names.py --checkpoint outputs/everyday/live/best.pt --out outputs/everyday/live/names.pt \\
        --teacher outputs/everyday/live_gpu --start outputs/everyday/live/names.pt
"""
import argparse
import copy
import sys
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from childsafe.classifier.models import load_checkpoint
from childsafe.data.everyday import labelled_view, placed_view
from childsafe.data.name_map import ours
from childsafe.evaluation.sessions import file_hash
from childsafe.vision.name_branch import NameBranch, trunk
from childsafe.vision.vocabulary import read
from train_everyday import to_gpu

DATA = ROOT / 'data/external/everyday'


class Crops:
    """Objects cut out by scripts/collect_names.py or scripts/pack_everyday_crops.py."""

    def __init__(self, folder, rows):
        self.bytes = np.memmap(Path(folder) / 'crops.bin', np.uint8, 'r')
        self.at, self.size = rows['at'].to_numpy(), rows['size'].to_numpy()
        self.boxes = rows[['bx0', 'by0', 'bx1', 'by1']].to_numpy(np.float32)

    def view(self, i, seed=None):
        """The picture the network sees; with a seed, moved and turned at random."""
        data = np.asarray(self.bytes[self.at[i]:self.at[i] + self.size[i]])
        crop = cv2.cvtColor(cv2.imdecode(data, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        out = (labelled_view(crop, self.boxes[i], 224, True) if seed is None else
               placed_view(crop, self.boxes[i], 224, np.random.default_rng(seed), True))
        return torch.from_numpy(np.ascontiguousarray(out)).permute(2, 0, 1)


def batches(crops, order, size, seed=None, threads=4):
    cv2.setNumThreads(1)
    with ThreadPoolExecutor(threads) as pool:
        waiting, at = deque(), 0
        while at < len(order) or waiting:
            while at < len(order) and len(waiting) < 4:
                part = order[at:at + size]
                waiting.append((part, [pool.submit(crops.view, i, None if seed is None else (seed, at, n)) for n, i in enumerate(part)]))
                at += size
            part, views = waiting.popleft()
            yield torch.tensor(np.asarray(part)), torch.stack([v.result() for v in views])


def load_state(file, checkpoint):
    saved = torch.load(file, map_location='cpu', weights_only=True)
    if saved['checkpoint'] != file_hash(checkpoint):
        raise SystemExit(f'{file} was not trained on {checkpoint}')
    if list(saved['names']) != list(read()):
        raise SystemExit(f'{file} was trained on another list of names')
    return saved['state']


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--crops', type=Path, default=DATA / 'names')
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--epochs', type=int, default=6)
    ap.add_argument('--per-epoch', type=int, default=36000)
    ap.add_argument('--batch', type=int, default=64)
    ap.add_argument('--lr', type=float, default=1.5e-4)
    ap.add_argument('--per-name', type=int, default=400)
    ap.add_argument('--minutes', type=float, default=90)
    ap.add_argument('--start', help='names file of the same checkpoint to go on from')
    ap.add_argument('--teacher', type=Path, help='folder with best.pt and names.pt of a larger network')
    ap.add_argument('--teacher-share', type=float, default=.7, help='part of the loss that comes from the teacher')
    ap.add_argument('--soft', type=float, default=2., help='temperature: higher shows more of what the teacher finds alike')
    a = ap.parse_args()
    names = list(read())
    number = {n: i for i, n in enumerate(names)}
    rows = pd.read_pickle(a.crops / 'rows.pkl')
    rows = rows[rows.groupby('c').cumcount() < a.per_name].reset_index(drop=True)
    y = torch.tensor(rows.c.map(number).to_numpy())
    count = torch.bincount(y, minlength=len(names)).float()
    seen, weight = (count > 0).cuda(), 1 / count[y] ** .6
    dev = pd.read_csv(DATA / 'crops.csv')
    dev = dev[dev.part == 'dev'].assign(c=lambda d: d.name.map(ours)).dropna(subset='c').reset_index(drop=True)
    yd = torch.tensor(dev.c.map(number).to_numpy())
    model, ck = load_checkpoint(a.checkpoint, 'cuda')
    model.eval().requires_grad_(False)
    branch = NameBranch.start_from(model, ck['arch'], len(names)).cuda()
    if a.start:
        branch.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in load_state(a.start, a.checkpoint).items()})
    teacher = None
    if a.teacher:
        big, big_ck = load_checkpoint(a.teacher / 'best.pt', 'cuda')
        big_names = NameBranch.start_from(big, big_ck['arch'], len(names)).cuda()
        big_names.load_state_dict(load_state(a.teacher / 'names.pt', a.teacher / 'best.pt'))
        for net in (big, big_names):
            net.eval().requires_grad_(False)
        teacher = lambda x: big_names(trunk(big, big_ck['arch'], x)).float()
    average = copy.deepcopy(branch).eval().requires_grad_(False)
    print(f'{len(rows)} objects, {int(seen.sum())} names; branch {sum(p.numel() for p in branch.parameters()) / 1e6:.1f} M weights', flush=True)
    head = [p for n, p in branch.named_parameters() if n.startswith('names')]
    body = [p for n, p in branch.named_parameters() if not n.startswith('names')]
    opt = torch.optim.AdamW([dict(params=body, lr=a.lr), dict(params=head, lr=a.lr * 8)], weight_decay=.05)
    steps = a.epochs * (a.per_epoch // a.batch)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, [a.lr, a.lr * 8], total_steps=steps + 1, pct_start=.1)
    crops, dev_crops = Crops(a.crops, rows), Crops(DATA, dev)
    scaler, began, step = torch.amp.GradScaler('cuda'), time.time(), 0
    for epoch in range(a.epochs):
        order = torch.multinomial(weight, a.per_epoch // a.batch * a.batch, replacement=True, generator=torch.Generator().manual_seed(epoch)).numpy()
        branch.train()
        total = 0.
        for part, x in batches(crops, order, a.batch, seed=epoch + 1):
            with torch.autocast('cuda', torch.float16):
                with torch.no_grad():
                    x = to_gpu(x, 'cuda', spoil=True)
                    middle = trunk(model, ck['arch'], x)
                    answers = teacher(x)[:, seen] if teacher else None
                scores = branch(middle)
            scores = scores.float()[:, seen]
            loss = F.cross_entropy(scores, (torch.cumsum(seen, 0) - 1)[y[part].cuda()], label_smoothing=0. if teacher else .05)
            if teacher:
                alike = F.kl_div((scores / a.soft).log_softmax(1), (answers / a.soft).log_softmax(1), log_target=True, reduction='batchmean')
                loss = (1 - a.teacher_share) * loss + a.teacher_share * a.soft ** 2 * alike
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(branch.parameters(), 1.)
            scaler.step(opt)
            scaler.update()
            plan.step()
            step += 1
            keep = min(.998, step / (step + 20))
            with torch.no_grad():
                for p, q in zip(average.parameters(), branch.parameters()):
                    p.lerp_(q, 1 - keep)
                for p, q in zip(average.buffers(), branch.buffers()):
                    p.copy_(q)
            total += loss.item()
            if step % 200 == 0:
                print(f'  step {step}/{steps} loss {total / 200:.3f} {time.time() - began:.0f}s', flush=True)
                total = 0.
        right = []
        with torch.inference_mode(), torch.autocast('cuda', torch.float16):
            for part, x in batches(dev_crops, np.arange(len(dev)), a.batch):
                s = average(trunk(model, ck['arch'], to_gpu(x, 'cuda'))).float().masked_fill(~seen, -1e4)
                right.append((s.argmax(1).cpu() == yd[part]).float())
        print(f'epoch {epoch + 1}: dev right {torch.cat(right).mean():.1%} {time.time() - began:.0f}s', flush=True)
        torch.save(dict(arch=ck['arch'], checkpoint=file_hash(a.checkpoint), names=names, seen=seen.cpu(), state={k: v.half() if v.is_floating_point() else v for k, v in average.state_dict().items()}), a.out)
        if time.time() - began > a.minutes * 60:
            break


if __name__ == '__main__':
    main()
