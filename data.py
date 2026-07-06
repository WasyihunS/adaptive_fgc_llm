from __future__ import annotations

from datasets import Dataset, load_dataset
import numpy as np

from config import DataConfig, HubConfig


def load_hf_dataset(hub_cfg: HubConfig, data_cfg: DataConfig):
    ds = load_dataset(hub_cfg.dataset_repo, split="train", token=hub_cfg.hf_token)
    if data_cfg.max_train_examples is not None and len(ds) > data_cfg.max_train_examples:
        ds = ds.shuffle(seed=data_cfg.seed).select(range(data_cfg.max_train_examples))
    return ds


def format_instruction(example: dict) -> str:
    instruction = example.get("instruction", "").strip()
    inp = example.get("input", "").strip()
    output = example.get("output", "").strip()
    if inp:
        return (
            "### Instruction:\n"
            f"{instruction}\n\n"
            "### Input:\n"
            f"{inp}\n\n"
            "### Response:\n"
            f"{output}"
        )
    return (
        "### Instruction:\n"
        f"{instruction}\n\n"
        "### Response:\n"
        f"{output}"
    )


def train_eval_split(ds, eval_fraction: float, seed: int):
    ds = ds.shuffle(seed=seed)
    eval_size = max(1, int(len(ds) * eval_fraction))
    eval_ds = ds.select(range(eval_size))
    train_ds = ds.select(range(eval_size, len(ds)))
    return train_ds, eval_ds


def tokenize_dataset(dataset, tokenizer, max_length: int):
    rows = [{"__raw__": row} for row in dataset]
    ds = Dataset.from_list(rows)

    def _tok(batch):
        texts = [format_instruction(x) for x in batch["__raw__"]]
        enc = tokenizer(
            texts,
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        enc["labels"] = enc["input_ids"].copy()
        return enc

    return ds.map(_tok, batched=True, remove_columns=ds.column_names)


def partition_dataset_iid(dataset, num_clients: int, seed: int):
    dataset = dataset.shuffle(seed=seed)
    shard_size = len(dataset) // num_clients
    shards = []
    for cid in range(num_clients):
        start = cid * shard_size
        end = len(dataset) if cid == num_clients - 1 else (cid + 1) * shard_size
        shards.append(dataset.select(range(start, end)))
    return shards


def partition_dataset_dirichlet(dataset, num_clients: int, alpha: float, seed: int):
    rng = np.random.default_rng(seed)
    proportions = rng.dirichlet([alpha] * num_clients)
    counts = (proportions * len(dataset)).astype(int)
    counts[0] += len(dataset) - counts.sum()
    shuffled = dataset.shuffle(seed=seed)
    shards = []
    start = 0
    for c in counts:
        shards.append(shuffled.select(range(start, start + int(c))))
        start += int(c)
    return shards


def build_client_shards(train_ds, data_cfg: DataConfig, num_clients: int):
    if data_cfg.partition == "iid":
        return partition_dataset_iid(train_ds, num_clients, data_cfg.seed)
    if data_cfg.partition == "dirichlet":
        return partition_dataset_dirichlet(train_ds, num_clients, data_cfg.dirichlet_alpha, data_cfg.seed)
    raise ValueError(f"Unsupported partition strategy: {data_cfg.partition}")
