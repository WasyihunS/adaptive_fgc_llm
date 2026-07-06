from __future__ import annotations

import gc
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import DataCollatorForLanguageModeling

from compression import ErrorFeedbackState, compress_update, reconstruct_update, store_error_feedback
from config import CompressionConfig, FederatedConfig, ModelConfig, PrivacyConfig, RuntimeConfig
from data import tokenize_dataset
from model import apply_update, build_lora_model, clone_trainable_state, compute_update, load_trainable_state
from privacy import PrivacyAccountant, SecureAggregator, dense_payload_wire_bytes, int32_to_uint32, privatize_update, uint32_to_int32
from utils import append_jsonl, ensure_dir, flatten_state_dict, make_logger, payload_nbytes, save_checkpoint, scalarize_metrics, unflatten_state_dict


def make_dataloader(tokenized_ds, tokenizer, batch_size: int):
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)
    return DataLoader(tokenized_ds, batch_size=batch_size, shuffle=True, collate_fn=collator)


def local_train_one_client(global_state, client_dataset, tokenizer, hub_cfg, model_cfg: ModelConfig, fed_cfg: FederatedConfig):
    model = build_lora_model(hub_cfg, model_cfg)
    load_trainable_state(model, global_state)
    model.train()

    tokenized = tokenize_dataset(client_dataset, tokenizer, model_cfg.max_length)
    loader = make_dataloader(tokenized, tokenizer, fed_cfg.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=fed_cfg.lr, weight_decay=fed_cfg.weight_decay)

    for _ in range(fed_cfg.local_epochs):
        for batch in loader:
            batch = {k: v.to(model_cfg.device) for k, v in batch.items()}
            out = model(**batch)
            out.loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

    local_state = clone_trainable_state(model)

    del model, optimizer, loader, tokenized
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return local_state


@torch.no_grad()
def evaluate(global_state, eval_dataset, tokenizer, hub_cfg, model_cfg: ModelConfig, batch_size: int = 1):
    model = build_lora_model(hub_cfg, model_cfg)
    load_trainable_state(model, global_state)
    model.eval()

    tokenized = tokenize_dataset(eval_dataset, tokenizer, model_cfg.max_length)
    loader = make_dataloader(tokenized, tokenizer, batch_size)

    losses = []
    correct = 0
    total = 0
    for batch in loader:
        batch = {k: v.to(model_cfg.device) for k, v in batch.items()}
        out = model(**batch)
        losses.append(out.loss.item())
        logits = out.logits[:, :-1, :]
        labels = batch["labels"][:, 1:]
        preds = logits.argmax(dim=-1)
        mask = labels != -100
        correct += ((preds == labels) & mask).sum().item()
        total += mask.sum().item()

    avg_loss = sum(losses) / max(1, len(losses))
    ppl = float(np.exp(min(avg_loss, 20.0)))
    acc = float(correct / max(1, total))

    del model, loader, tokenized
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {"eval_loss": avg_loss, "perplexity": ppl, "token_accuracy": acc}


def federated_train(
    hub_cfg,
    model_cfg: ModelConfig,
    comp_cfg: CompressionConfig,
    priv_cfg: PrivacyConfig,
    fed_cfg: FederatedConfig,
    runtime_cfg: RuntimeConfig,
    tokenizer,
    client_shards,
    eval_dataset,
):
    outdir = ensure_dir(runtime_cfg.output_dir)
    logger = make_logger(outdir)

    bootstrap_model = build_lora_model(hub_cfg, model_cfg)
    global_state = clone_trainable_state(bootstrap_model)
    del bootstrap_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    ef_states = {cid: ErrorFeedbackState() for cid in range(fed_cfg.num_clients)}
    accountant = PrivacyAccountant(mechanism=priv_cfg.dp_accountant, delta=priv_cfg.delta)
    secure_agg = SecureAggregator(range(fed_cfg.num_clients), ring_bits=comp_cfg.ring_bits) if priv_cfg.secure_aggregation else None

    metrics_path = outdir / "metrics.jsonl"
    round_summaries = []

    for rnd in range(fed_cfg.num_rounds):
        selected = random.sample(range(fed_cfg.num_clients), fed_cfg.clients_per_round)
        total_selected_examples = sum(len(client_shards[cid]) for cid in selected)
        logger.info(f"Round {rnd+1}/{fed_cfg.num_rounds} | selected={selected}")

        dense_secure_payloads = []
        plain_updates = []
        round_upload_bytes = 0
        round_download_bytes = 0

        for cid in tqdm(selected, desc=f"round-{rnd+1}", leave=False):
            local_state = local_train_one_client(global_state, client_shards[cid], tokenizer, hub_cfg, model_cfg, fed_cfg)
            update = compute_update(global_state, local_state)

            weight = len(client_shards[cid]) / max(1, total_selected_examples)
            weighted_update = {k: v * weight for k, v in update.items()}
            private_update = privatize_update(weighted_update, priv_cfg)

            payload, original_flat = compress_update(
                private_update,
                comp_cfg,
                rnd,
                fed_cfg.num_rounds,
                ef_states[cid] if comp_cfg.use_error_feedback else None,
            )

            round_download_bytes += payload_nbytes(global_state)

            if payload["mode"] == "dense_quant" and priv_cfg.secure_aggregation:
                q_int32 = payload["q"].numpy().astype(np.int32, copy=False)
                q_uint32 = int32_to_uint32(q_int32)
                masked_q = secure_agg.mask_client_vector(cid, q_uint32, rnd)
                dense_secure_payloads.append({
                    "client_id": cid,
                    "masked_q": masked_q,
                    "bits": payload["bits"],
                    "inv_scale": payload["inv_scale"],
                    "meta": payload["meta"],
                })
                round_upload_bytes += dense_payload_wire_bytes(masked_q, payload["bits"])

                if comp_cfg.use_error_feedback:
                    recon_flat = payload["q"].float() * payload["inv_scale"]
                    store_error_feedback(original_flat, recon_flat, ef_states[cid])
            else:
                reconstructed = reconstruct_update(payload)
                recon_flat, _ = flatten_state_dict(reconstructed)
                if comp_cfg.use_error_feedback:
                    store_error_feedback(original_flat, recon_flat, ef_states[cid])
                plain_updates.append((reconstructed, len(client_shards[cid])))
                round_upload_bytes += payload_nbytes(payload)

        if dense_secure_payloads:
            ref = dense_secure_payloads[0]
            agg_uint32 = secure_agg.aggregate_masked([x["masked_q"] for x in dense_secure_payloads])
            agg_int32 = uint32_to_int32(agg_uint32)
            agg_flat = torch.from_numpy(agg_int32.astype(np.int32)).float() * ref["inv_scale"]
            agg_update = unflatten_state_dict(agg_flat, ref["meta"])
            global_state = apply_update(global_state, agg_update)
            round_upload_bytes += secure_agg.round_key_exchange_bytes()
        else:
            total_examples = sum(n for _, n in plain_updates)
            agg_update = None
            for upd, n in plain_updates:
                w = n / max(1, total_examples)
                if agg_update is None:
                    agg_update = {k: v.clone().float() * w for k, v in upd.items()}
                else:
                    for k in agg_update:
                        agg_update[k] += upd[k].float() * w
            global_state = apply_update(global_state, agg_update)

        if priv_cfg.enable_dp:
            accountant.step(
                noise_multiplier=priv_cfg.noise_multiplier,
                sample_rate=fed_cfg.clients_per_round / fed_cfg.num_clients,
            )
            epsilon = accountant.epsilon()
        else:
            epsilon = None

        eval_metrics = evaluate(global_state, eval_dataset, tokenizer, hub_cfg, model_cfg, fed_cfg.batch_size)
        summary = {
            "round": rnd + 1,
            "epsilon": epsilon,
            "upload_bytes": int(round_upload_bytes),
            "download_bytes": int(round_download_bytes),
            "selected_clients": selected,
            **eval_metrics,
        }
        round_summaries.append(summary)
        append_jsonl(metrics_path, scalarize_metrics(summary))
        logger.info(str(summary))

        if runtime_cfg.save_every_round:
            save_checkpoint(outdir / f"checkpoint_round_{rnd+1}.pt", {
                "global_state": global_state,
                "round": rnd + 1,
                "metrics": round_summaries,
                "accountant": accountant.state_dict(),
            })

    return global_state, round_summaries
