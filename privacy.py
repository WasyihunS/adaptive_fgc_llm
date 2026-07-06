from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.kdf.hkdf import HKDF
from opacus.accountants import create_accountant

from config import CompressionConfig, PrivacyConfig
from utils import flatten_state_dict, unflatten_state_dict, payload_nbytes


def clip_update(update: dict[str, torch.Tensor], clip_norm: float) -> dict[str, torch.Tensor]:
    flat, meta = flatten_state_dict(update)
    norm = torch.norm(flat, p=2).item()
    coef = min(1.0, clip_norm / (norm + 1e-12))
    return unflatten_state_dict(flat * coef, meta)


def add_gaussian_noise(update: dict[str, torch.Tensor], noise_multiplier: float, clip_norm: float) -> dict[str, torch.Tensor]:
    flat, meta = flatten_state_dict(update)
    noise_std = noise_multiplier * clip_norm
    noisy = flat + torch.randn_like(flat) * noise_std
    return unflatten_state_dict(noisy, meta)


class PrivacyAccountant:
    def __init__(self, mechanism: str = "rdp", delta: float = 1e-5):
        self.accountant = create_accountant(mechanism=mechanism)
        self.delta = delta
        self.steps = 0

    def step(self, noise_multiplier: float, sample_rate: float) -> None:
        self.accountant.step(noise_multiplier=noise_multiplier, sample_rate=sample_rate)
        self.steps += 1

    def epsilon(self) -> float:
        return float(self.accountant.get_epsilon(delta=self.delta))

    def state_dict(self) -> dict:
        return {
            "history": getattr(self.accountant, "history", None),
            "mechanism": getattr(self.accountant, "mechanism", None),
            "steps": self.steps,
            "delta": self.delta,
        }


class SecureAggregator:
    """
    Cryptographic secure aggregation over a 2^ring_bits integer ring using:
    - X25519 pairwise ECDH
    - HKDF-SHA256 key derivation
    - ChaCha20 PRG for pairwise masks

    This implements the core all-online synchronous masking protocol:
    each client i adds masks with j>i and subtracts masks with j<i.
    Masks cancel exactly in the aggregate.

    Default path expects dense quantized int32 updates.
    """
    def __init__(self, client_ids: Iterable[int], ring_bits: int = 32):
        self.client_ids = list(client_ids)
        self.ring_bits = ring_bits
        self.modulus = 2 ** ring_bits
        self.private_keys = {cid: x25519.X25519PrivateKey.generate() for cid in self.client_ids}
        self.public_keys = {cid: self.private_keys[cid].public_key() for cid in self.client_ids}

    def public_key_bytes(self, cid: int) -> bytes:
        return self.public_keys[cid].public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )

    def round_key_exchange_bytes(self) -> int:
        return sum(len(self.public_key_bytes(cid)) for cid in self.client_ids)

    def _shared_secret(self, a: int, b: int) -> bytes:
        return self.private_keys[a].exchange(self.public_keys[b])

    def _pairwise_prg(self, a: int, b: int, round_idx: int, nbytes: int) -> bytes:
        lo, hi = sorted([a, b])
        shared = self._shared_secret(lo, hi)
        info = f"secureagg|round={round_idx}|pair={lo}-{hi}".encode()
        material = HKDF(
            algorithm=hashes.SHA256(),
            length=48,
            salt=None,
            info=info,
        ).derive(shared)
        key = material[:32]
        nonce = material[32:48]  # 16 bytes for ChaCha20 in cryptography
        cipher = Cipher(algorithms.ChaCha20(key, nonce), mode=None)
        enc = cipher.encryptor()
        return enc.update(b"\x00" * nbytes)

    def _mask_vector(self, client_id: int, peer_id: int, round_idx: int, length: int) -> np.ndarray:
        raw = self._pairwise_prg(client_id, peer_id, round_idx, length * 4)
        mask = np.frombuffer(raw, dtype=np.uint32, count=length).astype(np.uint64)
        return mask

    def mask_client_vector(self, client_id: int, qvec: np.ndarray, round_idx: int) -> np.ndarray:
        assert qvec.dtype == np.uint32
        masked = qvec.astype(np.uint64).copy()
        for peer_id in self.client_ids:
            if peer_id == client_id:
                continue
            mask = self._mask_vector(client_id, peer_id, round_idx, len(qvec))
            if client_id < peer_id:
                masked = (masked + mask) % self.modulus
            else:
                masked = (masked - mask) % self.modulus
        return masked.astype(np.uint32)

    def aggregate_masked(self, masked_payloads: list[np.ndarray]) -> np.ndarray:
        total = np.zeros_like(masked_payloads[0], dtype=np.uint64)
        for arr in masked_payloads:
            total = (total + arr.astype(np.uint64)) % self.modulus
        return total.astype(np.uint32)


def privatize_update(update: dict[str, torch.Tensor], priv_cfg: PrivacyConfig) -> dict[str, torch.Tensor]:
    if not priv_cfg.enable_dp:
        return update
    clipped = clip_update(update, priv_cfg.clip_norm)
    return add_gaussian_noise(clipped, priv_cfg.noise_multiplier, priv_cfg.clip_norm)


def int32_to_uint32(arr: np.ndarray) -> np.ndarray:
    return arr.view(np.uint32)


def uint32_to_int32(arr: np.ndarray) -> np.ndarray:
    return arr.view(np.int32)


def dense_payload_wire_bytes(qvec: np.ndarray, bits: int) -> int:
    # serialized quantized vector + bitwidth header + inverse-scale float64
    return int(qvec.nbytes + 4 + 8)
