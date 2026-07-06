from __future__ import annotations

from copy import deepcopy

from config import CompressionConfig, DataConfig, FederatedConfig, ModelConfig, PrivacyConfig


def apply_baseline(name: str, data_cfg: DataConfig, model_cfg: ModelConfig, comp_cfg: CompressionConfig, priv_cfg: PrivacyConfig, fed_cfg: FederatedConfig):
    if name == "dense_no_privacy":
        comp_cfg.mode = "fixed_dense_quant"
        comp_cfg.fixed_bits = 16
        priv_cfg.enable_dp = False
        priv_cfg.secure_aggregation = False
    elif name == "dense_dp_only":
        comp_cfg.mode = "fixed_dense_quant"
        comp_cfg.fixed_bits = 16
        priv_cfg.enable_dp = True
        priv_cfg.secure_aggregation = False
    elif name == "fixed8_secureagg":
        comp_cfg.mode = "fixed_dense_quant"
        comp_cfg.fixed_bits = 8
        priv_cfg.enable_dp = True
        priv_cfg.secure_aggregation = True
    elif name == "adaptive_private_secureagg":
        comp_cfg.mode = "adaptive_dense_quant"
        comp_cfg.min_bits = 4
        comp_cfg.max_bits = 16
        priv_cfg.enable_dp = True
        priv_cfg.secure_aggregation = True
    elif name == "topk_no_secureagg":
        comp_cfg.mode = "topk"
        comp_cfg.topk_ratio = 0.10
        priv_cfg.enable_dp = True
        priv_cfg.secure_aggregation = False
    else:
        raise ValueError(f"Unknown baseline: {name}")
    return data_cfg, model_cfg, comp_cfg, priv_cfg, fed_cfg
