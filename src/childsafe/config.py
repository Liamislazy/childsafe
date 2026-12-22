"""Config loading. Paths in the YAML are relative to the repo root.

A config file may start with `_base_: default.yaml` and list only the keys it changes
(e.g. configs/tuned_overrides.yaml written by the grid search).
"""
from __future__ import annotations

from pathlib import Path
import json

import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"
FULL_DATASET_CHECKPOINT = ROOT / "outputs" / "full_dataset_results" / "efficientnet_b0_robust_letterbox" / "best.pt"
# MobileNetV3-Large, 10 ChildSUn classes, canonical group split (no "other" class). Live until 23/12/2026.
MOBILENET_CHECKPOINT = ROOT / "outputs" / "kaggle_v3" / "childsafe" / "outputs" / "runs" / "mobilenetv3_large_100_group" / "best.pt"
# Networks that also learned from everyday photos (scripts/train_everyday.py): ConvNeXt-Small for machines with an NVIDIA
# card, and MobileNetV3-Large, taught by it, for the others.
EVERYDAY_CHECKPOINTS = {"gpu": ROOT / "outputs" / "everyday" / "live_gpu" / "best.pt",
                        "any": ROOT / "outputs" / "everyday" / "live" / "best.pt"}


def strong_gpu() -> bool:
    """An NVIDIA card with 4 GB or more (the smaller ones are also several times slower)."""
    try:
        import torch
        return torch.cuda.is_available() and torch.cuda.get_device_properties(0).total_memory > 3.5e9
    except Exception:
        return False


def live_checkpoint(fast: bool = False) -> Path:
    """The classifier for live use on this machine. fast: the small one even with a strong card."""
    kinds = ("gpu", "any") if not fast and EVERYDAY_CHECKPOINTS["gpu"].is_file() and strong_gpu() else ("any",)
    return next((EVERYDAY_CHECKPOINTS[k] for k in kinds if EVERYDAY_CHECKPOINTS[k].is_file()), MOBILENET_CHECKPOINT)


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _read(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = (json.load(f) if path.suffix.lower() == '.json' else yaml.safe_load(f)) or {}
    base = cfg.pop("_base_", None)
    return _merge(_read(path.parent / base), cfg) if base else cfg


def load_config(path: str | Path | None = None) -> dict:
    cfg = _read(Path(path) if path else DEFAULT_CONFIG)
    cfg["paths"] = {k: str((ROOT / v).resolve()) for k, v in cfg["paths"].items()}
    for key in ('weights', 'weights_gpu', 'weights_gpu_fast', 'supplemental_weights'):
        if cfg.get('detector',{}).get(key):
            cfg['detector'][key] = str((ROOT / cfg['detector'][key]).resolve())
    if cfg.get('object_memory', {}).get('file'):
        cfg['object_memory']['file'] = str((ROOT / cfg['object_memory']['file']).resolve())
    return cfg


def normalize_name(name: str) -> str:
    return "".join(ch for ch in name.lower() if ch.isalnum())
