from __future__ import annotations

import torch
from huggingface_hub import login
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from config import HubConfig, ModelConfig


def _torch_dtype(name: str):
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    return mapping[name]


def login_hf_if_needed(hub_cfg: HubConfig) -> None:
    if hub_cfg.hf_token:
        login(token=hub_cfg.hf_token, add_to_git_credential=False)


def build_tokenizer(hub_cfg: HubConfig, model_cfg: ModelConfig):
    login_hf_if_needed(hub_cfg)
    tokenizer = AutoTokenizer.from_pretrained(
        hub_cfg.model_repo,
        token=hub_cfg.hf_token,
        revision=hub_cfg.revision,
        use_fast=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def build_lora_model(hub_cfg: HubConfig, model_cfg: ModelConfig):
    login_hf_if_needed(hub_cfg)
    base = AutoModelForCausalLM.from_pretrained(
        hub_cfg.model_repo,
        token=hub_cfg.hf_token,
        revision=hub_cfg.revision,
        torch_dtype=_torch_dtype(model_cfg.torch_dtype),
        low_cpu_mem_usage=True,
    )
    if model_cfg.gradient_checkpointing:
        base.gradient_checkpointing_enable()
    base.config.use_cache = model_cfg.use_cache

    lora_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=model_cfg.lora_r,
        lora_alpha=model_cfg.lora_alpha,
        lora_dropout=model_cfg.lora_dropout,
        target_modules=list(model_cfg.target_modules),
        bias="none",
    )
    model = get_peft_model(base, lora_cfg)
    model.to(model_cfg.device)
    return model


def clone_trainable_state(model) -> dict[str, torch.Tensor]:
    return {
        name: p.detach().clone().cpu()
        for name, p in model.named_parameters()
        if p.requires_grad
    }


def load_trainable_state(model, state_dict: dict[str, torch.Tensor]) -> None:
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.requires_grad and name in state_dict:
                p.data.copy_(state_dict[name].to(device=p.device, dtype=p.dtype))


def compute_update(global_state: dict[str, torch.Tensor], local_state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: local_state[k] - global_state[k] for k in global_state}


def apply_update(global_state: dict[str, torch.Tensor], update: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {k: global_state[k] + update[k] for k in global_state}
