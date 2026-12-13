# Third-party notices and provenance

TernaryPEFT is distributed under Apache-2.0; see the repository `LICENSE`.
The notices below identify bundled/adapted source and upstream runtime or
format references. Separate licenses remain applicable to the named third-party
components.

## Bundled source

`src/ternarypeft/ptq_codec.py` is a **modified/adapted third-party component**, derived from `runtime/codec.py` in Prism ML's `Ternary-Bonsai-2.5-27B-mlx-2bit` repository at revision `aa432fd0e17612f6684e728d4d3c42b6656bcabb`. The upstream file defines `transcode` and `unpack`. TernaryPEFT relocated it into the installable package, reformatted it, added package documentation/type context, and adjusted integration; its codec algorithm is retained. The upstream file has no separate file-level copyright notice to preserve. The repository declares Apache-2.0 at this exact revision; its complete `LICENSE` is included in `licenses/PRISMML-BONSAI-MLX-LICENSE-2.0.txt`. The compatibility module `scripts/ptq_codec/codec.py` is TernaryPEFT glue and re-exports the package implementation.

Upstream source: [runtime/codec.py at the pinned revision](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit/blob/aa432fd0e17612f6684e728d4d3c42b6656bcabb/runtime/codec.py). Its SHA-256 is `7f7fd67637a7d9363eab8ebf7db59771830b690330ffef772379a0169ddb9608`. The package-local copy is intentionally modified and is not represented as an untouched upstream file. The copied PTQ block representations derive from the model's PTQ1_0 metadata and public PrismML/ggml layout definitions.

## Reference-only PrismML decoder and format sources

The implementation was checked against PrismML's `llama.cpp` fork at exact commit `cefef7c9d1415814ef2d00ca721ee1b8a6984d55` (`prism-b12368-cefef7c`). At that commit, `ggml/src/ggml-common.h` defines the PTQ1_0 block layout and `ggml/src/ggml-cpu/quants.c` / `ggml/src/ggml-cuda/convert.cu` contain reference decoding paths. These files are **reference-only**: TernaryPEFT does not bundle, copy, or modify their C/CUDA implementation. Their MIT license and original notice, `Copyright (c) 2023-2026 The ggml authors`, are preserved verbatim in `licenses/PRISM-LLAMA-CPP-MIT.txt` from the exact pinned commit. The native PrismML runtime and its `convert_lora_to_gguf.py` are external programs/dependencies, not bundled source.

## Development dependencies and external runtime

The recorded M8–M10 runtime used PyTorch 2.14.1+cu130, Transformers 5.24.1, Accelerate 1.16.0, GGUF 0.19.0, Safetensors 0.8.0, Hugging Face Hub 2.7.0, NumPy 2.5.5, and Requests 2.34.2. Exact requirement pins are in `requirements-colab.txt`; PyTorch came from the Colab runtime and was not pinned there. Relevant exact upstream licenses:

| Dependency | Observed license | Versioned upstream license |
|---|---|---|
| PyTorch 2.14.1+cu130 | Apache-2.0 plus bundled component licenses | [PyTorch v2.14.1](https://github.com/pytorch/pytorch/blob/v2.14.1/LICENSE) |
| Transformers 5.24.1 | Apache-2.0 | [Transformers v5.24.1](https://github.com/huggingface/transformers/blob/v5.24.1/LICENSE) |
| Accelerate 1.16.0 | Apache-2.0 | [Accelerate v1.16.0](https://github.com/huggingface/accelerate/blob/v1.16.0/LICENSE) |
| Safetensors 0.8.0 | Apache-2.0 | [Safetensors v0.8.0](https://github.com/huggingface/safetensors/blob/v0.8.0/LICENSE) |
| Hugging Face Hub 2.7.0 | Apache-2.0 | [Hub v2.7.0](https://github.com/huggingface/huggingface_hub/blob/v2.7.0/LICENSE) |
| NumPy 2.5.5 | BSD-3-Clause and additional component licenses | [NumPy v2.5.5](https://github.com/numpy/numpy/tree/v2.5.5) |
| Requests 2.34.2 | Apache-2.0 | [Requests v2.34.2](https://github.com/psf/requests/blob/v2.34.2/LICENSE) |
| PyYAML 6.0.4 | MIT | [PyYAML 6.0.4](https://github.com/yaml/pyyaml/blob/6.0.4/LICENSE) |
| GGUF Python 0.19.0 | MIT | [`gguf-py/LICENSE` at gguf-v0.19.0](https://github.com/ggml-org/llama.cpp/blob/gguf-v0.19.0/gguf-py/LICENSE) |

The native inference integration used the separate [PrismML `llama.cpp` fork at `cefef7c9d1415814ef2d00ca721ee1b8a6984d55`](https://github.com/PrismML-Eng/llama.cpp/tree/cefef7c9d1415814ef2d00ca721ee1b8a6984d55). Both the root `LICENSE` and `gguf-py/LICENSE` at that revision are MIT. Its `convert_lora_to_gguf.py` is invoked as an external program for adapter export; no Prism converter source is bundled or modified here. The exact root MIT license is included for its decoder/format reference material as described above.

The tested Bonsai PTQ1_0 model is separately distributed by Prism ML under Apache-2.0. Its [pinned model license](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/28a7093cc25bc151cc2b284c5570f12ce343fdcf/LICENSE) and [NOTICE](https://huggingface.co/prism-ml/Ternary-Bonsai-2.5-27B-GGUF/blob/28a7093cc25bc151cc2b284c5570f12ce343fdcf/NOTICE.txt) apply to the model and derived model artifacts. No model weights, adapters, activation caches, or optimizer states are included in the wheel, sdist, or source-only release archive.
