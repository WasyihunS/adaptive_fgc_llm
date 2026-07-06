from __future__ import annotations

import json
import logging
import os
import pickle
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def make_logger(output_dir: str | Path) -> logging.Logger:
    output_dir = ensure_dir(output_dir)
    logger = logging.getLogger(str(output_dir))
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    fh = logging.FileHandler(output_dir / "train.log")
    fh.setFormatter(fmt)
    logger.addHandler(sh)
    logger.addHandler(fh)
    return logger


def append_jsonl(path: str | Path, record: dict) -> None:
    path = Path(path)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_checkpoint(path: str | Path, state: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def load_checkpoint(path: str | Path) -> dict:
    return torch.load(path, map_location="cpu")


def payload_nbytes(x: Any) -> int:
    if hasattr(x, "nbytes"):
        return int(x.nbytes)
    if isinstance(x, (bytes, bytearray)):
        return len(x)
    if torch.is_tensor(x):
        return x.numel() * x.element_size()
    if isinstance(x, dict):
        return sum(payload_nbytes(v) for v in x.values())
    if isinstance(x, (list, tuple)):
        return sum(payload_nbytes(v) for v in x)
    if isinstance(x, (int, float, bool)):
        return 8
    if x is None:
        return 0
    return len(pickle.dumps(x))


def flatten_state_dict(state_dict: dict[str, torch.Tensor]) -> tuple[torch.Tensor, list[tuple[str, torch.Size, int]]]:
    parts = []
    meta = []
    for name, tensor in state_dict.items():
        flat = tensor.detach().contiguous().view(-1).float().cpu()
        parts.append(flat)
        meta.append((name, tensor.shape, flat.numel()))
    return torch.cat(parts, dim=0), meta


def unflatten_state_dict(flat: torch.Tensor, meta: list[tuple[str, torch.Size, int]]) -> dict[str, torch.Tensor]:
    out = {}
    idx = 0
    for name, shape, n in meta:
        out[name] = flat[idx: idx + n].view(shape).clone()
        idx += n
    return out


def scalarize_metrics(metrics: dict) -> dict:
    out = {}
    for k, v in metrics.items():
        if isinstance(v, (int, float, str, bool)) or v is None:
            out[k] = v
        elif torch.is_tensor(v) and v.numel() == 1:
            out[k] = v.item()
        else:
            out[k] = str(v)
    return out
