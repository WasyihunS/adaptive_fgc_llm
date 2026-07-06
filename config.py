from __future__ import annotations

from dataclasses import dataclass, field
import os
import torch


@dataclass
class HubConfig:
    dataset_repo: str = "flwrlabs/alpaca-gpt4"
    model_repo: str = "meta-llama/Llama-3.2-3B-Instruct"
    hf_token: str | None = field(default_factory=lambda: os.getenv("HF_TOKEN"))
    revision: str | None = None


@dataclass
class DataConfig:
    max_train_examples: int | None = 4000
    eval_fraction: float = 0.05
    seed: int = 42
    partition: str = "dirichlet"
    dirichlet_alpha: float = 0.5


@dataclass
class ModelConfig:
    max_length: int = 512
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    torch_dtype: str = "float16" if torch.cuda.is_available() else "float32"
    gradient_checkpointing: bool = True
    use_cache: bool = False
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")


@dataclass
class CompressionConfig:
    mode: str = "adaptive_dense_quant"  # adaptive_dense_quant | fixed_dense_quant | topk
    fixed_bits: int = 8
    min_bits: int = 4
    max_bits: int = 16
    variance_beta: float = 8.0
    value_clip: float = 0.05
    ring_bits: int = 32
    topk_ratio: float = 0.1
    use_error_feedback: bool = True


@dataclass
class PrivacyConfig:
    enable_dp: bool = True
    dp_accountant: str = "rdp"  # rdp | prv | gdp
    delta: float = 1e-5
    clip_norm: float = 1.0
    noise_multiplier: float = 0.8
    secure_aggregation: bool = True


@dataclass
class FederatedConfig:
    num_clients: int = 8
    clients_per_round: int = 4
    num_rounds: int = 5
    local_epochs: int = 1
    batch_size: int = 1
    lr: float = 2e-4
    weight_decay: float = 1e-4
    seed: int = 42


@dataclass
class RuntimeConfig:
    output_dir: str = "outputs/default"
    save_every_round: bool = True
    log_every_step: int = 10
