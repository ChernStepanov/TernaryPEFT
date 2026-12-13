# TernaryPEFT

**Native PyTorch adapter training for packed ternary LLMs.** TernaryPEFT keeps supported PTQ1_0 base weights packed, trains LoRA adapters with teacher-forced PyTorch operations, supports reusable frozen-prefix activation caches, and exports GGUF LoRA adapters for evaluation in the original inference runtime.

> **Alpha: 0.1.0a1.** Experimental and narrowly validated. The measured model is Bonsai 2.5 27B PTQ1_0 on one NVIDIA L4. This is not a general GGUF trainer or a production-ready model-quality claim.

| Frozen-prefix cached epoch | Peak allocated VRAM | Subsequent-epoch throughput |
|---:|---:|---:|
| 62.42 s | 1.74 GB | 5.383 supervised tokens/s |

Measured over 48 training examples with 60 of 64 transformer blocks frozen. This cached epoch is approximately **5.30× faster** than direct training and used **80.1% less peak allocated VRAM**. Cache construction took 396.44 s and is a one-time cost; it amortized during epoch two. These figures are narrow experimental measurements, not general performance guarantees.

## What it provides

- A PyTorch facade for teacher-forced forward, custom loss, backward, and optimizer steps while the base tensors remain packed.
- Chunked BF16 restoration of packed weights during computation; the full base is not stored as BF16/FP32.
- LoRA attachment to selected supported layers and ordinary user-owned PyTorch training loops.
- Fingerprinted, checksummed frozen-prefix activation caches with separate build, inspect, train, and cleanup operations.
- Safetensors adapter/checkpoint save and resume, plus GGUF LoRA export through a pinned external PrismML converter.
- Native PrismML evaluation; this package does not implement autoregressive generation.

## Validation

The full training/export/native-inference cycle has only been exercised on **PrismML Bonsai 2.5 27B PTQ1_0**, model revision `28a7093cc25bc151cc2b284c5570f12ce343fdcf`, using one Colab NVIDIA L4. It is an experimental support target, not a promise that other PTQ1_0 models or GGUF files work.

| M11 direct vs cached | Direct | Cached |
|---|---:|---:|
| Subsequent epoch | 331.10 s | 62.42 s |
| Peak allocated VRAM | 8.74 GB | 1.74 GB |
| Peak reserved VRAM | 14.59 GB | 2.22 GB |
| Supervised tokens/s | 1.015 | 5.383 |

The run used 48 training examples, a frozen prefix of 60/64 blocks, and 68 cache records. Cache construction was 396.44 s (92.94 MiB); a fresh training process loaded only the suffix and cache rows. The reported parity probe covered 12 updates at sequence lengths 128, 256, 512, and 1024: supervised logits, loss, gradients, and updated adapter parameters matched exactly in those paired updates. Full-epoch final weights were close, not bit-identical.

The frozen M6 Y-only positive control scored **0/8** exact on the held-out test split for the base, **8/8** after direct training, and **7/8** after cached training. Disabling the adapter restored base outputs exactly on all **56/56** evaluation prompts. This is a small synthetic symbolic-mapping control, not evidence of general instruction-following or conversational ability.

Known negative or incomplete results matter: a three-field control did not learn all fields; Torch/PrismML parity is approximate; the evaluations are small; physical GPUs with 4–12 GB VRAM were not tested (allocator caps on the L4 are not physical-GPU tests); cache construction is expensive; only a restricted suffix/module placement is validated; and SpeechLoRA/EmotionLoRA quality is unconfirmed.

### Supported model

Only the pinned Bonsai 2.5 27B PTQ1_0 revision has passed the end-to-end loader, training, export, and native-runtime checks. Other PTQ1_0 models, quantizers, and arbitrary GGUF files are unverified.

## Installation

Use a Python version and PyTorch build compatible with your CUDA system. The tested research environment used Python 3.13, PyTorch 2.14.1+cu130, Transformers 5.24.1, and GGUF 0.19.0. Install the matching PyTorch build separately using the official PyTorch instructions, then install TernaryPEFT:

```bash
python -m pip install --pre ternarypeft
```

For this local source candidate:

```bash
python -m pip install .
```

The wheel contains Python package code only. It does not include PyTorch CUDA binaries, PrismML, GGUF model weights, adapters, or a tokenizer/model snapshot. Installation and `import ternarypeft` do not download or load a model and do not require CUDA. The currently verified loader itself requires CUDA.

## Quick start

You need the original supported GGUF model and matching Hugging Face configuration/tokenizer files. `config_path` is required because the GGUF does not contain all metadata used by this experimental loader.

```python
import torch
from ternarypeft import TernaryModel

model = TernaryModel.from_gguf(
    "Bonsai-2.5-27B-PTQ1_0.gguf",
    config_path="model-config.json",
    tokenizer_path="tokenizer-snapshot",  # optional; pinned snapshot is fetched if omitted
    dtype="bfloat16",
    device="cuda",
)
model.add_adapter(
    name="speech",
    rank=8,
    alpha=16,
    layers="last:4",
    targets=["gate_proj", "up_proj", "down_proj"],
)
optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=5e-5)

# `batch` contains input_ids, attention_mask, and labels for a teacher-forced batch.
outputs = model(**batch)
loss = outputs.loss
optimizer.zero_grad(set_to_none=True)
loss.backward()
optimizer.step()

model.save_adapter("adapter-output")
```

`TernaryModel` currently supports one active adapter, BF16, zero LoRA dropout, and selected packed linear modules. It is a training facade, not a general `transformers.PreTrainedModel` replacement. See [API architecture and support boundaries](docs/architecture.md).

### Custom objectives

The model returns ordinary forward outputs. Use a user-defined differentiable objective and a standard optimizer; helper losses are available as `causal_token_cross_entropy` and `masked_kl_divergence`.

```python
from ternarypeft import TernaryModel, causal_token_cross_entropy

outputs = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"])
loss = causal_token_cross_entropy(outputs.logits, batch["labels"])
```

A complete toy example is in [`examples/custom_loss.py`](examples/custom_loss.py). It requires the user to supply model files and batches.

## Frozen-prefix activation cache

Caching stores hidden states after a frozen prefix so later runs can load and train only the suffix. Build/inspect/clean commands are in `scripts/activation_cache.py`; the M11 runner documents cache-backed training. A cache is bound to the exact base weights, tokenizer, template, token IDs, prefix boundary, hidden-state dtype, attention/position convention, and zero-dropout frozen prefix. Changing any of these requires a rebuild. Do not cache a prefix that is trainable or stochastic.

The cache is reusable across processes when those compatibility checks pass. Fresh-process reads were verified on the same L4 host; transfer to a second physical GPU was not tested.

## Checkpoints, export, and inference

Training checkpoints preserve adapter weights, optimizer/scheduler and RNG state, run metadata, and checksums; the training CLI can resume from a validated checkpoint. `save_adapter()` writes portable adapter weights and configuration. `export_adapter(path, prism_root=...)` invokes the externally installed, pinned PrismML LoRA converter. The base GGUF is not modified or requantized.

Run generation and quality evaluation with the matching original PrismML runtime. The package's `native-eval` CLI and scripts are experimental research tooling, not a bundled inference engine. Keep the base model and PrismML installation under their own license terms and follow their usage instructions.

## Reproducibility

See the [activation cache commands](scripts/activation_cache.py), [Colab setup notes](COLAB.md), and [architecture and support boundaries](docs/architecture.md). Model files, adapters, activation caches, optimizer states, and generated model artifacts are excluded from this source distribution.

## Limitations

- One Bonsai PTQ1_0 revision and one L4 research environment are validated.
- No broad architecture, arbitrary GGUF, CPU training, or alternative-GPU support is claimed.
- No confirmed physical 4–12 GB GPU support; allocator limits on an L4 are not equivalent.
- Numerical Torch-to-PrismML agreement is approximate.
- Cache build time and host-RAM cost can outweigh savings for short runs.
- Adapter placement, active-adapter count, dtype, and dropout support are restricted.
- Application-specific SpeechLoRA and EmotionLoRA quality is not established.
- The package is alpha software; review the limits above and validate it against your own data before relying on it.

## Roadmap

Improve portability and documentation around the current tested layout first. Additional model families, multi-adapter training, broader precision support, and lower-memory hardware remain future work and are not promised by this alpha.

## Contributing, security, and license

See [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Please report security issues privately as described in `SECURITY.md`.

The source declares Apache-2.0. Third-party model/runtime rights are separate; see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

Citation metadata: [`CITATION.cff`](CITATION.cff).
