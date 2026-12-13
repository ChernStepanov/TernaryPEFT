<p align="center">
  <img src="docs/readme/mark.svg" width="100" alt="TernaryPEFT">
</p>

<h1 align="center">TernaryPEFT</h1>

<p align="center">
  <strong>Train adapters. Keep the original ternary model.</strong><br>
  PyTorch fine-tuning for packed LLMs, reusable activation caches and GGUF LoRA export.
</p>

<p align="center">
  <a href="LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache--2.0-537c96?style=flat-square"></a>
  <img alt="Version: 0.1.0a1" src="https://img.shields.io/badge/version-0.1.0a1-d69c55?style=flat-square">
  <img alt="PyTorch" src="https://img.shields.io/badge/backend-PyTorch-EE4C2C?style=flat-square">
  <img alt="Validated format: PTQ1_0" src="https://img.shields.io/badge/validated-PTQ1__0-279b85?style=flat-square">
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#benchmarks">Benchmarks</a> ·
  <a href="#support-and-limitations">Support</a>
</p>

<p align="center">
  <img src="docs/readme/benchmark.svg" width="100%" alt="Training benchmark: cached epochs take 62.42 seconds instead of 331.10, and peak allocated VRAM drops from 8.74 GB to 1.74 GB.">
</p>

> **Alpha · 0.1.0a1.** Validated end to end on one model: Bonsai 2.5 27B PTQ1_0, using one NVIDIA L4. The figures above describe cached suffix training on 48 examples, with 60 of 64 transformer blocks frozen. They exclude the one-time cache construction cost. This is not a general-purpose GGUF trainer.

## Why TernaryPEFT?

A packed ternary model is small enough to run efficiently, but fine-tuning it is a different problem. TernaryPEFT lets you attach LoRA adapters to the original packed model and train them using ordinary PyTorch code, without keeping a full BF16 copy of the base model in GPU memory or requantizing the original weights.

When only the last few layers are trainable, there is another opportunity: the earlier, frozen layers produce the same hidden states for the same inputs. Instead of computing those states again every epoch, you can save them once and train just the remaining layers.

<table>
  <tr>
    <td width="50%" valign="top"><strong>01 · Train on packed weights</strong><br><br>Keep the original base tensors packed. Restore weights in BF16 chunks when they are needed for computation.</td>
    <td width="50%" valign="top"><strong>02 · Reuse the frozen prefix</strong><br><br>Build a checked activation cache once and load only the suffix into GPU memory during compatible training runs.</td>
  </tr>
  <tr>
    <td valign="top"><strong>03 · Use your own PyTorch loop</strong><br><br>Choose the loss, optimizer and supported LoRA targets. Save and resume training checkpoints.</td>
    <td valign="top"><strong>04 · Export back to GGUF</strong><br><br>Save adapters as Safetensors and export GGUF LoRA through the external PrismML converter for native inference.</td>
  </tr>
</table>

## Installation

Install a PyTorch build compatible with your CUDA system first, following the [official PyTorch installation instructions](https://pytorch.org/get-started/locally/).

**From source**

Run from the root of the TernaryPEFT checkout:

```bash
python -m pip install .
```

**From PyPI**

```bash
python -m pip install --pre ternarypeft
```

The package does not bundle model weights, CUDA binaries, PrismML, or tokenizer files. Installing or importing it does not download a model or initialize CUDA. The currently validated model loader requires CUDA.

The research environment used Python 3.13, PyTorch `2.14.1+cu130`, Transformers `5.24.1` and GGUF `0.19.0`. See [Colab setup notes](COLAB.md) for the experimental setup.

## Quick start

You need the original supported GGUF and its matching Hugging Face configuration. The loader requires `config_path` because the GGUF alone does not provide every piece of metadata it uses.

### 1. Load the base and attach a LoRA adapter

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
```

### 2. Train with PyTorch

Provide your own teacher-forced `batch`, containing `input_ids`, `attention_mask` and `labels`. This is a minimal single-step example; dataset loading and batching are left to your training loop.

```python
optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=5e-5)

outputs = model(**batch)
loss = outputs.loss
optimizer.zero_grad(set_to_none=True)
loss.backward()
optimizer.step()
```

### 3. Save the adapter

```python
model.save_adapter("adapter-output")
```

The base GGUF remains unchanged. The example uses direct training; enabling the activation cache is a separate workflow described below.

`TernaryModel` is an experimental training facade, not a drop-in replacement for `transformers.PreTrainedModel`. It currently supports one active adapter, BF16, zero LoRA dropout and selected packed linear modules. See the [API and architecture documentation](docs/architecture.md).

## How it works

<p align="center">
  <img src="docs/readme/workflow.svg" width="100%" alt="Tokenized examples pass through the frozen prefix once. Hidden states are stored on disk, then read by a separate suffix-only training process which produces LoRA adapters.">
</p>

### Packed weights

The base model stays in its packed representation. During a forward pass, the required weights are restored in BF16 chunks. Only the selected adapter parameters are updated by the optimizer.

### Frozen-prefix activation cache

In the validated Bonsai configuration, the first 60 blocks are frozen and adapters are attached to selected MLP projections in the final four blocks.

- **Prepare:** run the frozen prefix over the tokenized dataset and store its output hidden states.
- **Train:** load the cached states and the model suffix. Run the forward pass, loss, backward pass and optimizer step on that suffix.
- **Reuse:** read the same cache in a fresh process for another compatible training run, without recomputing or loading the frozen prefix onto the GPU.

The cache is fingerprinted and checksummed. Its compatibility depends on the base weights, tokenizer, chat template, token IDs, prefix boundary, hidden-state dtype, attention/position convention and a fully frozen, zero-dropout prefix. Change any of those and you must rebuild it. Do not cache a trainable or stochastic prefix.

The [cache utility](scripts/activation_cache.py) provides build, inspect and cleanup operations; the `ternarypeft train` command supports cache-backed training. Fresh-process reuse on the same L4 host is verified. Transfer to another physical GPU is not yet verified.

## Benchmarks

### Training time and memory

| Metric | Direct | Cached |
| :--- | ---: | ---: |
| Subsequent epoch | 331.10 s | **62.42 s** |
| Peak allocated VRAM | 8.74 GB | **1.74 GB** |
| Peak reserved VRAM | 14.59 GB | **2.22 GB** |
| Supervised tokens/s | 1.015 | **5.383** |

The cached epoch was **5.30× faster** and used **80.1% less peak allocated VRAM**. Allocated and reserved memory are PyTorch measurements, not total physical device usage or minimum GPU requirements.

### When does caching pay off?

<p align="center">
  <img src="docs/readme/amortization.svg" width="100%" alt="Including cache construction, one cached epoch takes 458.86 seconds versus 331.09 direct. Two cached epochs take 521.28 seconds versus 662.19 direct.">
</p>

Building the cache took **396.44 s** for 68 records (92.94 MiB). A single epoch was slower when this preparation cost was included. By the end of the second epoch, the cached run had saved 140.91 s in total. The benefit depends on dataset size, sequence lengths, suffix placement and how often the cache is reused.

<details>
<summary>Benchmark setup and numerical checks</summary>

- Model: PrismML Bonsai 2.5 27B PTQ1_0, revision <code>28a7093cc25bc151cc2b284c5570f12ce343fdcf</code>.
- Hardware: one Colab NVIDIA L4.
- Corpus: 48 training examples; 68 cached records, including validation and fixed-length diagnostic examples.
- Placement: 60 of 64 frozen blocks in the prefix.
- A fresh process trained the suffix using the cache without loading all 64 blocks onto the GPU.
- Twelve paired update probes covered 128, 256, 512 and 1024 tokens. Supervised-position logits, loss, gradients and updated adapter parameters matched exactly in those probes.
- Full-epoch training produced close, but not bit-identical, final adapter weights.
- Physical 4–12 GB GPUs were not tested. Allocator caps on the L4 are not physical-GPU tests.

</details>

### Does the adapter actually learn?

A small frozen synthetic task tested whether the model could learn an arbitrary symbolic mapping, export the adapter, and reproduce the skill in native PrismML.

| Synthetic positive control | Exact held-out answers |
| :--- | ---: |
| Original base | 0 / 8 |
| Direct training | **8 / 8** |
| Cached training | **7 / 8** |

Disabling the adapter restored the original outputs on **56/56** evaluation prompts. Both training approaches passed the narrow acquisition test, although the cached run missed one held-out answer that the direct run got right.

This is not a general language-quality benchmark. A more complex three-field mapping failed its full acquisition criterion, and conversational, speech and emotion adapter quality remains unconfirmed.

## Custom training objectives

The training facade returns ordinary forward outputs. You can use a differentiable loss of your own or the provided `causal_token_cross_entropy` and `masked_kl_divergence` helpers.

```python
from ternarypeft import causal_token_cross_entropy

outputs = model(
    input_ids=batch["input_ids"],
    attention_mask=batch["attention_mask"],
)
loss = causal_token_cross_entropy(outputs.logits, batch["labels"])
```

See [`examples/custom_loss.py`](examples/custom_loss.py) for a more complete example using user-supplied model files and batches.

## Checkpoints, export and inference

| Operation | What it provides |
| :--- | :--- |
| Training checkpoint | Adapter, optimizer/scheduler and RNG state, run metadata and checksums; validated resume through the training CLI. |
| `save_adapter()` | Portable adapter weights and configuration. |
| `export_adapter(path, prism_root=...)` | GGUF LoRA export using the externally installed, pinned PrismML converter. |
| Native evaluation | Generation and quality checks through the matching PrismML runtime. |

TernaryPEFT handles teacher-forced training, not autoregressive generation. Its `native-eval` CLI and scripts are experimental tools for evaluating the exported adapter in the original runtime. Neither PrismML nor the model is bundled with the package.

## Support and limitations

| Component | Current scope |
| :--- | :--- |
| Model | Bonsai 2.5 27B PTQ1_0, pinned revision only. |
| Training | CUDA, BF16, one active LoRA adapter, zero LoRA dropout, selected packed linear modules. |
| Activation caching | Fully frozen prefix, fixed inputs and compatible execution settings. |
| Export and inference | GGUF LoRA via the matching external PrismML converter and runtime. |

Other PTQ1_0 models, quantizers and arbitrary GGUF files are not validated end to end. CPU training and other GPU architectures are not established. PyTorch-to-PrismML numerical agreement is approximate, and cache construction and host RAM can outweigh the benefits on short runs. The small synthetic evaluations do not establish production readiness or general instruction-following quality.

Roadmap: improve portability, documentation and reproducibility on the current supported layout before expanding model families, precision options, multi-adapter training or low-memory hardware support.

## Documentation

| Resource | Description |
| :--- | :--- |
| [Architecture](docs/architecture.md) | API, design and support boundaries. |
| [Colab setup](COLAB.md) | Experimental environment and setup. |
| [Activation cache](scripts/activation_cache.py) | Cache operations. |
| [Custom loss example](examples/custom_loss.py) | User-defined training objectives. |
| [Contributing](CONTRIBUTING.md) | Development and contribution guidance. |
| [Security](SECURITY.md) | Private vulnerability reporting. |
| [Citation](CITATION.cff) | Citation metadata. |

Model files, adapters, activation caches, optimizer states and generated model artifacts are excluded from the source distribution.

## License

TernaryPEFT is distributed under the [Apache License 2.0](LICENSE). Third-party model and runtime rights are separate. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for attribution and upstream license information.

<p align="center"><sub>Original packed model · PyTorch training · Native GGUF adapters</sub></p>
