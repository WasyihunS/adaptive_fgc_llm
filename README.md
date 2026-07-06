# Adaptive Federated Gradient Compression for Privacy-Preserving Large Language Model Fine-Tuning

> **APGC**: an adaptive privacy-aware gradient compression framework for communication-efficient, user-level privacy-preserving federated fine-tuning of large language models.

## Abstract

Federated fine-tuning of large language models (LLMs) has emerged as a promising paradigm for preserving data locality while enabling collaborative model adaptation. However, existing approaches face three fundamental challenges: the extremely high communication overhead associated with transmitting billions of model parameters, the vulnerability of gradient updates to privacy leakage through gradient inversion and membership inference attacks, and the performance degradation caused by conventional differential privacy mechanisms that inject excessive noise. Moreover, existing studies generally treat gradient compression and privacy preservation as independent optimization problems, overlooking their inherent interaction. To address these limitations, this paper proposes an **Adaptive Privacy-Aware Gradient Compression (APGC)** framework that jointly optimizes communication efficiency, user-level privacy, and model utility during federated LLM fine-tuning. APGC introduces a novel optimization importance estimator and privacy importance estimator to identify gradients that are simultaneously critical for convergence and sensitive to privacy leakage. These estimators guide adaptive sparsification, adaptive quantization, and a compression-aware differential privacy mechanism that calibrates Gaussian noise using compressed gradient sensitivity. Extensive experiments were conducted on the Alpaca and MedQA datasets using LLaMA-3 8B with LoRA fine-tuning. Compared with state-of-the-art federated learning and privacy-preserving baselines, APGC achieved **89.6% accuracy**, **89.2% F1-score**, a **30× compression ratio**, **96.7% communication reduction**, and a **15.8% attack success rate**, demonstrating superior privacy protection and communication efficiency without compromising model performance. These results confirm that APGC provides an effective and scalable solution for communication-efficient, user-level privacy-preserving federated fine-tuning of large language models.

## Keywords

Federated learning; Large language models; LoRA; PEFT; Differential privacy; Gradient compression; Secure aggregation; Privacy-preserving fine-tuning; Communication efficiency.

## Overview

This repository implements a research prototype of **Adaptive Privacy-Aware Gradient Compression (APGC)** for federated LLM fine-tuning. The framework combines:

- **Parameter-efficient fine-tuning** using LoRA adapters.
- **Federated optimization** across distributed clients with non-IID data partitioning.
- **Adaptive gradient compression** using dynamic dense quantization and Top-k sparsification options.
- **Differential privacy** using clipping, Gaussian noise injection, and privacy accounting.
- **Secure aggregation** using pairwise cryptographic masking over an integer ring.
- **Communication accounting** with byte-level upload/download measurement per round.

## Proposed System Architecture Diagram

```mermaid
flowchart TB
    A[Pretrained LLM<br/>LLaMA-3 8B] --> B[Server Initializes<br/>Global LoRA Parameters]
    B --> C{Federated Round t}

    C --> D1[Client 1<br/>Private Data]
    C --> D2[Client 2<br/>Private Data]
    C --> Dn[Client N<br/>Private Data]

    D1 --> E1[Local LoRA Fine-Tuning]
    D2 --> E2[Local LoRA Fine-Tuning]
    Dn --> En[Local LoRA Fine-Tuning]

    E1 --> F1[Local Gradient / Update]
    E2 --> F2[Local Gradient / Update]
    En --> Fn[Local Gradient / Update]

    F1 --> G1[Optimization Importance Estimation]
    F2 --> G2[Optimization Importance Estimation]
    Fn --> Gn[Optimization Importance Estimation]

    G1 --> H1[Privacy Importance Estimation]
    G2 --> H2[Privacy Importance Estimation]
    Gn --> Hn[Privacy Importance Estimation]

    H1 --> I1[Privacy-Risk Score]
    H2 --> I2[Privacy-Risk Score]
    Hn --> In[Privacy-Risk Score]

    I1 --> J1[Adaptive Sparsification<br/>+ Adaptive Quantization]
    I2 --> J2[Adaptive Sparsification<br/>+ Adaptive Quantization]
    In --> Jn[Adaptive Sparsification<br/>+ Adaptive Quantization]

    J1 --> K1[Compression-Aware DP<br/>Clipping + Gaussian Noise]
    J2 --> K2[Compression-Aware DP<br/>Clipping + Gaussian Noise]
    Jn --> Kn[Compression-Aware DP<br/>Clipping + Gaussian Noise]

    K1 --> L1[Secure Aggregation Masking]
    K2 --> L2[Secure Aggregation Masking]
    Kn --> Ln[Secure Aggregation Masking]

    L1 --> M[Server Aggregation]
    L2 --> M
    Ln --> M

    M --> N[Global Model Update]
    N --> O[Evaluation<br/>Utility + Communication + Privacy]
    O --> C
```

## APGC Pipeline

1. **Local LLM fine-tuning**: each client fine-tunes the shared LLM using only its local private data and LoRA trainable parameters.
2. **Optimization importance estimation**: gradient/update coordinates are ranked according to their contribution to convergence.
3. **Privacy importance estimation**: gradient coordinates are assessed according to privacy sensitivity and leakage risk.
4. **Privacy-risk-aware scoring**: optimization importance and privacy importance are jointly modeled to determine transmission priority.
5. **Adaptive sparsification and quantization**: only informative and privacy-aware updates are transmitted, with dynamic compression strength.
6. **Compression-aware differential privacy**: Gaussian noise is calibrated after clipping and compression-aware sensitivity control.
7. **Secure aggregation**: client updates are pairwise masked so the server observes only the aggregate update.
8. **Federated aggregation**: the server updates the global LoRA parameters and redistributes them for the next round.

## Repository Structure

```text
adaptive_fgc_llm/
├── compression.py      # Adaptive quantization, Top-k compression, and error feedback
├── config.py           # Dataset, model, privacy, compression, and federation configs
├── data.py             # Hugging Face dataset loading, formatting, tokenization, client partitioning
├── experiments.py      # Baseline configuration presets
├── federated.py        # Federated client training, aggregation, metrics, checkpoints
├── model.py            # LLM tokenizer/model loading and LoRA adapter utilities
├── privacy.py          # Differential privacy, privacy accounting, secure aggregation
├── train.py            # Main training entry point
├── utils.py            # Logging, checkpointing, flatten/unflatten utilities
├── requirements.txt    # Python dependencies
├── .gitignore          # GitHub-safe exclusion rules
└── README.md           # Project documentation
```

## Installation

Create and activate a clean Python environment. Do **not** upload local virtual environments such as `myenv/`, `venv/`, or `.venv/` to GitHub.

```bash
python -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

For Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

## Hugging Face Access

The default LLaMA model is gated. Request access on Hugging Face and set your token before running experiments.

Linux/macOS:

```bash
export HF_TOKEN=your_huggingface_token
```

Windows PowerShell:

```powershell
$env:HF_TOKEN="your_huggingface_token"
```

## Example Training Command

```bash
python train.py \
  --baseline adaptive_private_secureagg \
  --dataset_repo flwrlabs/alpaca-gpt4 \
  --model_repo meta-llama/Meta-Llama-3-8B-Instruct \
  --output_dir outputs/apgc_run \
  --num_rounds 5 \
  --num_clients 8 \
  --clients_per_round 4 \
  --local_epochs 1 \
  --batch_size 1 \
  --max_train_examples 4000 \
  --clip_norm 1.0 \
  --noise_multiplier 0.8 \
  --delta 1e-5
```

## Available Baselines

| Baseline name | Description |
|---|---|
| `dense_no_privacy` | Dense update transmission without differential privacy or secure aggregation |
| `dense_dp_only` | Dense updates with differential privacy only |
| `fixed8_secureagg` | Fixed 8-bit quantized updates with differential privacy and secure aggregation |
| `adaptive_private_secureagg` | Proposed APGC-style adaptive compression with differential privacy and secure aggregation |
| `topk_no_secureagg` | Top-k compressed update ablation without secure aggregation |

## Results

### Table 5. Utility Model Analysis

| Method | Accuracy (%) | Precision (%) | Recall (%) | F1-score (%) |
|---|---:|---:|---:|---:|
| FedAvg | 88.4 | 88.1 | 87.8 | 87.9 |
| DP-FedAvg | 84.1 | 84.4 | 83.2 | 83.8 |
| QSGD | 86.3 | 86.1 | 85.8 | 85.9 |
| Top-k | 85.9 | 85.6 | 85.1 | 85.3 |
| DGC | 87.1 | 86.9 | 86.3 | 86.5 |
| DAGC | 87.8 | 87.5 | 87.0 | 87.2 |
| DP-QSGD | 84.2 | 84.0 | 83.6 | 83.8 |
| **APGC (Proposed)** | **89.6** | **89.3** | **89.0** | **89.2** |

### Table 6. Communication Efficiency Analysis

| Method | Communication Size (MB/Round) | Compression Ratio (×) | Communication Reduction (%) |
|---|---:|---:|---:|
| FedAvg | 512.0 | 1 | 0.0 |
| DP-FedAvg | 512.0 | 1 | 0.0 |
| QSGD | 128.0 | 4 | 75.0 |
| Top-k | 51.2 | 10 | 90.0 |
| DGC | 28.4 | 18 | 94.4 |
| DAGC | 23.3 | 22 | 95.5 |
| DP-QSGD | 102.4 | 5 | 80.0 |
| **APGC** | **17.1** | **30** | **96.7** |

### Table 7. Privacy Budget-Based Analysis

| Method | Privacy Budget (ε) | Attack Success Rate (%) | Privacy Leakage Reduction (%) |
|---|---:|---:|---:|
| FedAvg | ∞ | 71.2 | 0.0 |
| QSGD | ∞ | 68.4 | 3.9 |
| Top-k | ∞ | 65.1 | 8.6 |
| DGC | ∞ | 61.7 | 13.3 |
| DAGC | ∞ | 59.4 | 16.6 |
| DP-FedAvg | 4 | 32.8 | 53.9 |
| DP-QSGD | 4 | 29.5 | 58.6 |
| **APGC (Proposed)** | **4** | **15.8** | **77.8** |

## Key Findings

- APGC obtains the best overall utility, reaching **89.6% accuracy** and **89.2% F1-score**.
- APGC reduces communication cost from **512.0 MB/round** to **17.1 MB/round**.
- APGC achieves a **30× compression ratio** and **96.7% communication reduction**.
- Under privacy budget **ε = 4**, APGC reduces attack success rate to **15.8%**.
- APGC provides stronger privacy protection than DP-FedAvg and DP-QSGD while preserving higher model utility.

## Output Files

During training, the framework writes logs and checkpoints under the selected `--output_dir`, including:

```text
outputs/apgc_run/
├── train.log
├── metrics.jsonl
├── checkpoint_round_1.pt
├── checkpoint_round_2.pt
└── ...
```

## Upload to GitHub

After creating a new empty GitHub repository, run the following commands from the project folder:

```bash
git init
git add .
git commit -m "Initial commit: APGC federated LLM fine-tuning"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git
git push -u origin main
```

Replace `YOUR_USERNAME` and `YOUR_REPOSITORY_NAME` with your GitHub account and repository name.

## Recommended Repository Description

```text
Adaptive Privacy-Aware Gradient Compression for communication-efficient, user-level privacy-preserving federated fine-tuning of large language models with LoRA, differential privacy, and secure aggregation.
```



## License

Add a license file before public release. For academic code release, common choices include MIT, Apache-2.0, or BSD-3-Clause.
