# Reproducible Colab procedure (experimental)

Use one L4 at a time. The runtime must contain the pinned PrismML checkout and original `prism-ml/Ternary-Bonsai-2.5-27B-GGUF` PTQ1_0 base. The quick verification build disables optional FlashAttention template variants while keeping the original PrismML CUDA backend and PTQ1_0 kernels enabled; inference speed from this build must not be presented as a fully optimized PrismML benchmark. Verify model revision and SHA-256 before training. Do not use the edited AtomicChat GGUF as the base for this experiment.

## Install and stage

1. Restore the package environment pins from `requirements-colab.txt`.
2. Set `TERNARYPEFT_BASE_GGUF`, `TERNARYPEFT_CONFIG`, `TERNARYPEFT_TOKENIZER`, `TERNARYPEFT_PACKED_CACHE`, `TERNARYPEFT_PRISM_ROOT`, and `TERNARYPEFT_OUTPUT`.
3. Run `python -m ternarypeft.pipeline preflight --config configs/bonsai-ptq1.json`. It prints the model hash, GPU, VRAM and disk state and refuses to proceed if the expected model revision/hash is wrong.
4. Run `python -m ternarypeft.pipeline train --config ... --dataset <generic-sft.jsonl> --steps 50 --save-every 5`.
5. To evaluate any existing checkpoint later, run `export` then `evaluate`; training is not repeated.

## Frozen-prefix activation cache

Build cache files as an independent step, once per fixed model/tokenizer/template/prefix/dtype:

```bash
python scripts/activation_cache.py build --config configs/bonsai-ptq1.json \
  --cache-dir /content/activation-cache \
  --data examples/m6-y-only/y-only-train.jsonl \
  --data examples/m6-y-only/y-only-validation.jsonl
python scripts/activation_cache.py info --cache-dir /content/activation-cache
python -m ternarypeft.train --config configs/bonsai-ptq1.json \
  --dataset examples/m6-y-only/y-only-train.jsonl \
  --validation-dataset examples/m6-y-only/y-only-validation.jsonl \
  --output runs/cached --steps 192 --save-every 24 \
  --activation-cache-dir /content/activation-cache --skip-prefix-load
```

The build command must run with the pinned base available. Subsequent cached training loads the trainable suffix on GPU and verifies cache records rather than silently rebuilding missing rows. `info` prints signature, row count, byte size, and manifest coverage. `clean` removes only one named fingerprint directory and requires its fingerprint repeated as confirmation. Cache rows bind the exact token IDs and assume all-one attention and the same position convention; do not reuse after changing base weights, tokenizer, chat template, prefix boundary, hidden-state dtype, sequence IDs, position/attention assumptions, or trainable-prefix status. Dropout in a cached prefix is unsupported. Fresh-process reads on the same L4 host were verified, including CPU deserialization. Transfer between physical devices has not been tested; BF16 storage alone is not evidence of cross-device numerical compatibility.

The orchestration is sequential: the training Python process exits before Prism starts. Do not run competing CUDA cells or sessions. The report must preserve all command lines, package pins, checkpoint hashes, GGUF hashes, logs, native responses, timings and VRAM observations.

## Experimental gates

Before a production-support claim, complete the teacher-forced 1,000-token parity suite, packed-linear dense-gradient check, 128/256/512/1024 throughput and VRAM measurements, a ≤50-step 16-example diagnostic with saved checkpoints, native GGUF-LoRA loading and numerical delta comparison, adapter on/off/return-to-base checks, and native speed/VRAM benchmarks. The M7 32-train/8-holdout EmotionLoRA v2 candidate is a narrowly scoped experiment and must not be trained until a human independently approves the review sheet and freezes the exact hashes. A reviewed 400-example corpus is not required for that limited pilot; it would be a separate expansion, not a prerequisite or a production-quality guarantee.
