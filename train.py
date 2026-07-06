from __future__ import annotations

import argparse

from config import CompressionConfig, DataConfig, FederatedConfig, HubConfig, ModelConfig, PrivacyConfig, RuntimeConfig
from data import build_client_shards, load_hf_dataset, train_eval_split
from experiments import apply_baseline
from federated import federated_train
from model import build_tokenizer
from utils import set_seed


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=str, default="adaptive_private_secureagg")
    p.add_argument("--output_dir", type=str, default="outputs/default")
    p.add_argument("--dataset_repo", type=str, default="flwrlabs/alpaca-gpt4")
    p.add_argument("--model_repo", type=str, default="meta-llama/Llama-2-7b")
    p.add_argument("--hf_token", type=str, default=None)
    p.add_argument("--max_train_examples", type=int, default=512)
    p.add_argument("--eval_fraction", type=float, default=0.05)
    p.add_argument("--num_clients", type=int, default=4)
    p.add_argument("--clients_per_round", type=int, default=2)
    p.add_argument("--num_rounds", type=int, default=3)
    p.add_argument("--local_epochs", type=int, default=1)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--partition", type=str, default="dirichlet")
    p.add_argument("--dirichlet_alpha", type=float, default=0.5)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--clip_norm", type=float, default=1.0)
    p.add_argument("--noise_multiplier", type=float, default=0.8)
    p.add_argument("--delta", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main():
    args = parse_args()

    hub_cfg = HubConfig(dataset_repo=args.dataset_repo, model_repo=args.model_repo, hf_token=args.hf_token)
    data_cfg = DataConfig(
        max_train_examples=args.max_train_examples,
        eval_fraction=args.eval_fraction,
        seed=args.seed,
        partition=args.partition,
        dirichlet_alpha=args.dirichlet_alpha,
    )
    model_cfg = ModelConfig(max_length=args.max_length)
    comp_cfg = CompressionConfig()
    priv_cfg = PrivacyConfig(clip_norm=args.clip_norm, noise_multiplier=args.noise_multiplier, delta=args.delta)
    fed_cfg = FederatedConfig(
        num_clients=args.num_clients,
        clients_per_round=args.clients_per_round,
        num_rounds=args.num_rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
    )
    runtime_cfg = RuntimeConfig(output_dir=args.output_dir)

    data_cfg, model_cfg, comp_cfg, priv_cfg, fed_cfg = apply_baseline(
        args.baseline, data_cfg, model_cfg, comp_cfg, priv_cfg, fed_cfg
    )

    set_seed(args.seed)
    tokenizer = build_tokenizer(hub_cfg, model_cfg)
    ds = load_hf_dataset(hub_cfg, data_cfg)
    train_ds, eval_ds = train_eval_split(ds, data_cfg.eval_fraction, data_cfg.seed)
    client_shards = build_client_shards(train_ds, data_cfg, fed_cfg.num_clients)

    federated_train(
        hub_cfg=hub_cfg,
        model_cfg=model_cfg,
        comp_cfg=comp_cfg,
        priv_cfg=priv_cfg,
        fed_cfg=fed_cfg,
        runtime_cfg=runtime_cfg,
        tokenizer=tokenizer,
        client_shards=client_shards,
        eval_dataset=eval_ds,
    )


if __name__ == "__main__":
    main()
