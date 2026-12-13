# Contributing

TernaryPEFT is experimental research software. Keep claims tied to reproducible measurements and preserve the distinction between Torch teacher-forced training and PrismML native inference.

## Development setup

Install a PyTorch build suitable for your system, then install the project and development tools:

```bash
python -m pip install -e '.[dev]'
ruff check src tests examples/custom_loss.py examples/sft.py scripts/activation_cache.py
pytest -q -m 'not gpu'
```

Fast unit tests must not download full model weights or require a GPU. Put full-model checks behind an explicit GPU test marker and document exact model and runtime revisions.

## Pull requests

- Add a regression test for behavior changes.
- Do not check in model weights, packed caches, credentials, private datasets, or generated corpora.
- Preserve third-party attribution and report exact hardware/software for new performance numbers.
- Do not add a custom CUDA/Triton/Vulkan kernel without a separately approved design discussion.
