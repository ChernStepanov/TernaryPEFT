# Changelog

## 0.1.0a1 — alpha release

- Extracted packed Bonsai PTQ1_0 teacher-forced training, frozen-prefix activation caching, checkpointing, and GGUF LoRA export into the `ternarypeft` package.
- Added a small `TernaryModel` PyTorch facade for custom training loops and loss functions.
- Measured direct and cached training on one L4; cache-backed subsequent epochs were 5.30× faster with 80.1% lower peak allocated VRAM in the measured 48-example run. These figures are narrow experimental measurements, not general performance guarantees.
- Verified a narrow Y-only mapping positive control in native PrismML. This does not establish general instruction-following or application-specific adapter quality.
- Added package builds, source-only distribution rules, CI checks, security/citation metadata, and a manually gated OIDC publishing workflow.
- No model weights, adapters, activation caches, optimizer states, notebooks, or JSONL corpus files are part of wheel/sdist.
- The public source snapshot uses a clean single-commit history and excludes private experiments, model weights, adapters, and application corpora.
