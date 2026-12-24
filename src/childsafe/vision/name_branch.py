"""A branch of the crop classifier that knows many names (scripts/train_names.py).

The classifier has 14 rough classes and decides what counts as dangerous. The branch copies its last blocks and learns
the names in configs/ten_vat.txt; the first blocks are shared, so naming an object costs a small part of a second look.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn

# Blocks of the shared part. The rest is copied: about a quarter of the work for ConvNeXt-Small.
CONVNEXT_SHARED = 21        # of the 27 blocks of stage 3
MOBILENET_SHARED = 11       # of the 20 blocks


def trunk(model, arch: str, x):
    """What the classifier and the branch both need."""
    if arch.startswith('convnext'):
        x = model.stem(x)
        x = model.stages[1](model.stages[0](x))
        x = model.stages[2].downsample(x)
        return model.stages[2].blocks[:CONVNEXT_SHARED](x)
    if arch.startswith('mobilenetv3'):
        x = model.bn1(model.conv_stem(x))
        return _flat(model)[:MOBILENET_SHARED](x)
    raise ValueError(f'no name branch for {arch}')


def rest(model, arch: str, x):
    """The classifier's own last blocks: (scores, features), as ObjectClassifier wants them."""
    if arch.startswith('convnext'):
        x = model.norm_pre(model.stages[3](model.stages[2].blocks[CONVNEXT_SHARED:](x)))
    else:
        x = _flat(model)[MOBILENET_SHARED:](x)
    features = model.forward_head(x, pre_logits=True)
    return model.get_classifier()(features), features


def _flat(model):
    return nn.Sequential(*(block for stage in model.blocks for block in stage))


class NameBranch(nn.Module):
    def __init__(self, body, pool, width, names):
        super().__init__()
        self.body, self.pool, self.names = body, pool, nn.Linear(width, names)
        self.drop = nn.Dropout(.2)

    @classmethod
    def start_from(cls, model, arch, names):
        model = copy.deepcopy(model).float().requires_grad_(True)
        width = model.get_classifier().in_features
        if arch.startswith('convnext'):
            body = nn.Sequential(model.stages[2].blocks[CONVNEXT_SHARED:], model.stages[3], model.norm_pre)
            model.head.fc = nn.Identity()
            return cls(body, model.head, width, names)
        body = _flat(model)[MOBILENET_SHARED:]
        pool = nn.Sequential(model.global_pool, model.conv_head, getattr(model, 'norm_head', nn.Identity()), model.act2, model.flatten)
        return cls(body, pool, width, names)

    def features(self, middle):
        return self.pool(self.body(middle))

    def forward(self, middle):
        return self.names(self.drop(self.features(middle)))


@dataclass
class Names:
    """What a trained branch can say: `names[i]` belongs to score i; `seen` marks those it had photos of."""
    names: list
    seen: object                # bool array
    weights: dict               # {detector weights file: [own score, YOLO's name]}, see vision/many_names.py


def load_names(file, model, arch, checksum, device):
    """(Names, branch). A branch works only on the network it was trained with, because they share the first blocks."""
    saved = torch.load(file, map_location='cpu', weights_only=True)
    if saved['arch'] != arch or saved['checkpoint'] != checksum:
        print(f'{file} not used: it was trained with another network; run scripts/train_names.py again')
        return None, None
    branch = NameBranch.start_from(model, arch, len(saved['names']))
    branch.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in saved['state'].items()})
    return Names(saved['names'], saved['seen'].numpy(), saved.get('mix', {})), branch.to(device).eval().requires_grad_(False)
