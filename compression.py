from __future__ import annotations

from dataclasses import dataclass, field
import math

import torch

from config import CompressionConfig
from utils import flatten_state_dict, unflatten_state_dict


@dataclass
class ErrorFeedbackState:
    residual_flat: torch.Tensor | None = None
    meta: list[tuple[str, torch.Size, int]] | None = None


def add_error_feedback(update: dict[str, torch.Tensor], state: ErrorFeedbackState) -> tuple[torch.Tensor, list]:
    flat, meta = flatten_state_dict(update)
    if state.residual_flat is not None:
        flat = flat + state.residual_flat
    state.meta = meta
    return flat, meta


def store_error_feedback(original_flat: torch.Tensor, reconstructed_flat: torch.Tensor, state: ErrorFeedbackState) -> None:
    state.residual_flat = (original_flat - reconstructed_flat).detach().cpu()


def adaptive_bitwidth(flat: torch.Tensor, round_idx: int, num_rounds: int, cfg: CompressionConfig) -> int:
    variance = torch.var(flat).item()
    schedule = round_idx / max(1, num_rounds - 1)
    score = cfg.variance_beta * variance + schedule
    if score < 0.25:
        return cfg.min_bits
    if score < 0.75:
        return max(cfg.min_bits, min(cfg.max_bits, 8))
    return cfg.max_bits


def quantize_dense(flat: torch.Tensor, bits: int, value_clip: float) -> tuple[torch.Tensor, float]:
    levels = 2 ** (bits - 1) - 1
    clipped = torch.clamp(flat, -value_clip, value_clip)
    scale = levels / max(value_clip, 1e-12)
    q = torch.round(clipped * scale).to(torch.int32)
    return q.cpu(), 1.0 / scale


def dequantize_dense(q: torch.Tensor, inv_scale: float) -> torch.Tensor:
    return q.float() * inv_scale


def compress_dense_quant(update: dict[str, torch.Tensor], cfg: CompressionConfig, round_idx: int, num_rounds: int, ef_state: ErrorFeedbackState | None = None):
    if ef_state is None:
        flat, meta = flatten_state_dict(update)
    else:
        flat, meta = add_error_feedback(update, ef_state)

    if cfg.mode == "fixed_dense_quant":
        bits = cfg.fixed_bits
    else:
        bits = adaptive_bitwidth(flat, round_idx, num_rounds, cfg)

    q, inv_scale = quantize_dense(flat, bits, cfg.value_clip)
    payload = {
        "mode": "dense_quant",
        "bits": bits,
        "inv_scale": inv_scale,
        "q": q,
        "meta": meta,
    }
    return payload, flat


def reconstruct_dense_quant(payload) -> dict[str, torch.Tensor]:
    flat = dequantize_dense(payload["q"], payload["inv_scale"])
    return unflatten_state_dict(flat, payload["meta"])


def compress_topk(update: dict[str, torch.Tensor], cfg: CompressionConfig, ef_state: ErrorFeedbackState | None = None):
    if ef_state is None:
        flat, meta = flatten_state_dict(update)
    else:
        flat, meta = add_error_feedback(update, ef_state)
    k = max(1, int(cfg.topk_ratio * flat.numel()))
    _, idx = torch.topk(flat.abs(), k)
    vals = flat[idx]
    payload = {
        "mode": "topk",
        "indices": idx.cpu(),
        "values": vals.cpu(),
        "shape": flat.shape,
        "meta": meta,
    }
    return payload, flat


def reconstruct_topk(payload) -> dict[str, torch.Tensor]:
    flat = torch.zeros(payload["shape"], dtype=torch.float32)
    flat[payload["indices"].long()] = payload["values"].float()
    return unflatten_state_dict(flat, payload["meta"])


def compress_update(update: dict[str, torch.Tensor], cfg: CompressionConfig, round_idx: int, num_rounds: int, ef_state: ErrorFeedbackState | None = None):
    if cfg.mode in {"adaptive_dense_quant", "fixed_dense_quant"}:
        return compress_dense_quant(update, cfg, round_idx, num_rounds, ef_state)
    if cfg.mode == "topk":
        return compress_topk(update, cfg, ef_state)
    raise ValueError(f"Unsupported compression mode: {cfg.mode}")


def reconstruct_update(payload) -> dict[str, torch.Tensor]:
    if payload["mode"] == "dense_quant":
        return reconstruct_dense_quant(payload)
    if payload["mode"] == "topk":
        return reconstruct_topk(payload)
    raise ValueError(f"Unsupported payload mode: {payload['mode']}")
