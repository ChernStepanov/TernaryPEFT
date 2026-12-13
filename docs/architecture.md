# Architecture and support status

```mermaid
flowchart LR
  GGUF[Original Bonsai PTQ1_0 GGUF] --> Loader[GGUF mapping and packed loader]
  Cache[Optional packed safetensors cache] --> Loader
  Loader --> Torch[PyTorch teacher-forced forward]
  Torch --> Adapter[Trainable LoRA matrices]
  Adapter --> Checkpoint[Safetensors checkpoint]
  Checkpoint --> Export[PrismML GGUF LoRA converter]
  GGUF --> Prism[Original PrismML CUDA runtime]
  Export --> Prism
  Prism --> Eval[Native generation and evaluation]
```

Base tensors stay in PTQ1_0 packed form in the model state. The current research loader dequantizes a matrix into bounded chunks for each forward/backward call and restores values directly to BF16. It does not keep a full BF16 or FP32 copy of the complete base model. The adapter parameters alone receive gradients.

## Verified boundary

- Tested base: PrismML Bonsai 2.5 27B PTQ1_0, model repository revision `28a7093cc25bc151cc2b284c5570f12ce343fdcf`, SHA-256 `929560ec9d37cf3cadd4b00cc87b51c570082a628dd830b4692dc0b2ed18dbbe`.
- Tested trainer hardware: one NVIDIA L4 (24 GB class), PyTorch 2.14.1+cu130, Transformers 5.24.1. The local runtime used for authoring may differ; see the experiment report for pinned remote versions.
- Tested native runtime: PrismML checkout `cefef7c9d1415814ef2d00ca721ee1b8a6984d55`; CUDA enabled. Optional FlashAttention template variants were disabled for build time.
- Verified a 16-example, 50-step SpeechLoRA diagnostic, checkpoint save/resume, GGUF export, and native adapter load/evaluation. This establishes a working diagnostic path, not task quality or broad model support.
- Base teacher-forced comparison was approximate (mean KL 0.027279; top-1 agreement 95.14% over 1,029 positions). Adapter Torch↔Prism effect agreement is also approximate, not bitwise parity.
- Atomic checkpoint persistence and exact interrupted/resumed equivalence are covered by CPU toy-model tests; the optimizer, RNG, run config, immutable files, and checksums are saved. The full Bonsai path is still bounded to the tested runtime.
- Optional frozen-prefix activation caching has a separate build/info/clean interface, content hashes, fingerprinted compatibility checks, and suffix-only model loading for subsequent cached training. The cache is only validated for the documented Bonsai/L4 setup; transfer to other physical GPUs is unverified.
- Weighted causal CE and same-context KL helpers have CPU gradient tests. The default objective remains ordinary token-mean CE.

## Explicitly unsupported or unverified

Arbitrary GGUF architectures, FP16/FP8 training, multiple active independently weighted adapters in the PyTorch facade, dropout, multi-epoch Bonsai activation-cache training, packed sequence training, CPU training, and other GPUs are not claimed. The single-row cache measurement does not establish a general training speedup or amortized corpus throughput. Fused optimizer and gradient-checkpoint options still need matched Bonsai/L4 benchmarks. The checkpoint format preserves generic optimizer state for the covered model, but no cross-architecture resume guarantee is claimed. Native Prism adapter on/off was measured by the experiment harness; the simple Python facade is for training and export only.
