# Adaptive Federated Gradient Compression for Privacy-Preserving LLM Fine-Tuning

Ready-to-run research package for:
- dataset: `flwrlabs/alpaca-gpt4`
- model: `meta-llama/Llama-2-7b`
- federated LoRA fine-tuning
- publication-grade DP accounting with Opacus accountant
- cryptographic secure aggregation using X25519 + HKDF + ChaCha20-based pairwise masking
- exact byte-level communication accounting
- checkpointing, JSONL logging, perplexity and token-level accuracy

## Important access note
`meta-llama/Llama-2-7b` is a gated model on Hugging Face. You must first accept the Meta Llama 2 license and have access to the repository, then provide a Hugging Face token.

## Setup

### Unix/Linux/macOS (bash/zsh)
```bash
pip install -r requirements.txt
export HF_TOKEN=your_huggingface_token
```

### Windows (PowerShell)
```powershell
pip install -r requirements.txt
$env:HF_TOKEN=\"your_huggingface_token\"
```

### Windows (cmd)
```cmd
pip install -r requirements.txt
set HF_TOKEN=your_huggingface_token
```

**Note**: Replace `your_huggingface_token` with your actual HF token from https://huggingface.co/settings/tokens.

For persistent environment variable (survives terminal restarts):
- **PowerShell**: `[Environment]::SetEnvironmentVariable(\"HF_TOKEN\", \"your_token\", \"User\")` then restart VSCode/terminal.
- **cmd**: `setx HF_TOKEN \"your_token\"` then restart.

## Example
```bash
python train.py \\
  --baseline adaptive_private_secureagg \\
  --output_dir outputs/run1 \\
  --num_rounds 3 \\
  --clients_per_round 2 \\
  --num_clients 4 \\
  --local_epochs 1 \\
  --batch_size 1 \\
  --max_train_examples 256
```

## Baselines
- `dense_no_privacy`
- `dense_dp_only`
- `fixed8_secureagg`
- `adaptive_private_secureagg`
- `topk_no_secureagg`

## Notes
- The secure aggregation path is implemented for dense quantized updates, which is compatible with cryptographic masking over an integer ring.
- The `topk_no_secureagg` baseline remains available for ablation, but sparse support itself is visible to the server and therefore is not the default privacy-preserving setting.
