# SPDX-License-Identifier: Apache-2.0
"""Small experimental PyTorch facade for the verified Bonsai PTQ1_0 loader."""
from __future__ import annotations

import json
import hashlib
import re
import os
import tempfile
from pathlib import Path
from typing import Iterable, cast

import torch

from .bonsai_runtime import PackedEmbedding, PackedLinear, load_model


class TernaryModel(torch.nn.Module):
    """Training-only facade over the frozen packed Bonsai PTQ1_0 model.

    The base remains packed. This class intentionally exposes no autoregressive
    ``generate`` method; use the original PrismML runtime for inference.
    """

    def __init__(self, core: torch.nn.Module, tokenizer, *, model_path: Path,
                 config_path: Path, cache_path: Path, device: str,
                 base_model_sha256: str | None = None):
        super().__init__()
        self.core = core
        self.tokenizer = tokenizer
        self.model_path = model_path
        self.config_path = config_path
        self.cache_path = cache_path
        self.device = device
        self.base_model_sha256 = base_model_sha256
        self.adapter_name: str | None = None
        self.adapter_config: dict | None = None

    @classmethod
    def from_gguf(cls, path: str | Path, *, config_path: str | Path,
                  tokenizer_path: str | Path | None = None,
                  cache_path: str | Path | None = None,
                  dtype: str | torch.dtype = "bfloat16", device: str = "cuda") -> "TernaryModel":
        """Load the tested PTQ1_0 Bonsai architecture for teacher-forced training.

        ``config_path`` and ``tokenizer_path`` refer to the matching HF metadata
        snapshot; GGUF does not carry all runtime configuration required by the
        current experimental architecture loader.
        """
        model_path = Path(path).expanduser().resolve()
        config_path = Path(config_path).expanduser().resolve()
        if not model_path.is_file():
            raise FileNotFoundError(model_path)
        if not config_path.is_file():
            raise FileNotFoundError(config_path)
        if device != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("the experimental Bonsai PTQ1_0 loader currently requires CUDA")
        if dtype not in ("bfloat16", torch.bfloat16):
            raise ValueError("only bfloat16 is currently supported and verified")
        tokenizer_path_obj = Path(tokenizer_path).expanduser().resolve() if tokenizer_path else None
        cache = Path(cache_path).expanduser().resolve() if cache_path else model_path.with_suffix(".packed.safetensors")
        core, tokenizer, _, _ = load_model(
            config_path, model_path=model_path, rank=0, target_last_blocks=0,
            target_modules=(), tokenizer_path=tokenizer_path_obj,
            packed_cache_path=cache,
        )
        digest = hashlib.sha256()
        with model_path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        return cls(core, tokenizer, model_path=model_path, config_path=config_path,
                   cache_path=cache, device=device, base_model_sha256=digest.hexdigest())

    def add_adapter(self, *, name: str = "default", rank: int = 8, alpha: float = 16,
                    layers: str | Iterable[int] = "last:4",
                    targets: Iterable[str] = ("gate_proj", "up_proj", "down_proj"),
                    target_regex: str | None = None, dropout: float = 0.0) -> dict:
        """Attach one trainable LoRA adapter to selected packed linear layers.

        ``layers`` accepts ``"last:N"`` or an explicit iterable of zero-based
        layer indices. This first public facade supports one active adapter and
        zero dropout; the argument remains explicit to fail early if requested.
        """
        if self.adapter_name is not None:
            raise RuntimeError("this experimental facade supports one active adapter at a time")
        if rank < 1 or alpha <= 0:
            raise ValueError("rank and alpha must be positive")
        if dropout != 0:
            raise ValueError("dropout is not implemented in the current packed linear layer")
        layer_count = len(getattr(self.core, "config").layer_types)
        if isinstance(layers, str):
            match = re.fullmatch(r"last:(\d+)", layers)
            if not match or int(match.group(1)) < 1:
                raise ValueError("layers string must use the form 'last:N' with N >= 1")
            n = int(match.group(1))
            selected_layers = set(range(max(0, layer_count - n), layer_count))
        else:
            selected_layers = {int(i) for i in layers}
            if not selected_layers or min(selected_layers) < 0 or max(selected_layers) >= layer_count:
                raise ValueError(f"layer indices must be in [0, {layer_count - 1}]")
        target_set = set(targets)
        if not target_set and target_regex is None:
            raise ValueError("provide at least one target module or target_regex")
        matcher = re.compile(target_regex) if target_regex else None
        selected = []
        for module_path, module in self.core.named_modules():
            if not isinstance(module, PackedLinear):
                continue
            m = re.match(r"model\.layers\.(\d+)\.(.+)", module_path)
            if not m or int(m.group(1)) not in selected_layers:
                continue
            leaf = m.group(2).split(".")[-1]
            if leaf not in target_set and not (matcher and matcher.search(module_path)):
                continue
            module.add_adapter(name, rank, alpha, dtype=torch.bfloat16)
            module.A.weight.requires_grad_(True)
            module.B.weight.requires_grad_(True)
            selected.append(module_path)
        if not selected:
            raise ValueError("adapter selection matched no packed linear layers")
        self.adapter_name = name
        self.adapter_config = {
            "peft_type": "LORA", "task_type": "CAUSAL_LM", "r": rank,
            "lora_alpha": alpha, "lora_dropout": 0.0, "bias": "none",
            "target_modules": sorted(target_set), "layers": sorted(selected_layers),
            "target_regex": target_regex, "base_model_name_or_path": str(self.model_path),
            "revision": "28a7093cc25bc151cc2b284c5570f12ce343fdcf",
            "base_model_sha256": self.base_model_sha256,
        }
        self.core.train()
        trainable = list(self.trainable_parameters())
        params = sum(p.numel() for p in trainable)
        logical_model_params = sum(p.numel() for p in self.core.parameters())
        for module in self.core.modules():
            if isinstance(module, (PackedLinear, PackedEmbedding)):
                packed = cast(torch.Tensor, module.packed)
                logical_model_params += packed.shape[0] * packed.shape[1] * 16
        return {"adapter": name, "modules": selected, "trainable_parameters": params,
                "trainable_fraction": params / logical_model_params}

    def forward(self, *args, **kwargs):
        return self.core(*args, **kwargs)

    def trainable_parameters(self):
        return (p for p in self.core.parameters() if p.requires_grad)

    def save_adapter(self, path: str | Path) -> Path:
        from safetensors.torch import save_file
        from .checkpoint import adapter_state
        if self.adapter_name is None or self.adapter_config is None:
            raise RuntimeError("call add_adapter() before saving")
        directory = Path(path)
        if directory.suffix:
            directory.parent.mkdir(parents=True, exist_ok=True)
            weights_path = directory
            config_path = directory.with_name("adapter_config.json")
        else:
            directory.mkdir(parents=True, exist_ok=True)
            weights_path = directory / "adapter_model.safetensors"
            config_path = directory / "adapter_config.json"
        weight_temp = weights_path.with_name(f".{weights_path.name}.{os.getpid()}.tmp")
        config_temp = config_path.with_name(f".{config_path.name}.{os.getpid()}.tmp")
        try:
            save_file(adapter_state(self.core), str(weight_temp))
            config_temp.write_text(json.dumps(self.adapter_config, indent=2) + "\n", encoding="utf-8")
            os.replace(weight_temp, weights_path)
            os.replace(config_temp, config_path)
        finally:
            weight_temp.unlink(missing_ok=True)
            config_temp.unlink(missing_ok=True)
        return weights_path

    def load_adapter(self, path: str | Path) -> int:
        """Load a previously saved adapter into the currently selected modules."""
        if self.adapter_name is None or self.adapter_config is None:
            raise RuntimeError("call add_adapter() with the matching selection before loading")
        from .checkpoint import load_adapter

        source = Path(path).expanduser().resolve()
        config_path = (source / "adapter_config.json" if source.is_dir()
                       else source.with_name("adapter_config.json"))
        if not config_path.is_file():
            raise FileNotFoundError(f"adapter configuration not found: {config_path}")
        saved = json.loads(config_path.read_text(encoding="utf-8"))
        for key in ("r", "lora_alpha"):
            if key in saved and saved[key] != self.adapter_config[key]:
                raise ValueError(f"adapter {key} mismatch: checkpoint={saved[key]}, selected={self.adapter_config[key]}")
        if "revision" in saved and saved["revision"] != self.adapter_config.get("revision", saved["revision"]):
            raise ValueError("adapter base-model revision does not match the selected base")
        if (saved.get("base_model_sha256") and self.base_model_sha256
                and saved["base_model_sha256"] != self.base_model_sha256):
            raise ValueError("adapter base-model SHA-256 does not match the selected GGUF")
        return load_adapter(self.core, source)

    def export_adapter(self, path: str | Path, *, prism_root: str | Path) -> Path:
        """Export the current adapter through the pinned PrismML converter."""
        if self.adapter_name is None:
            raise RuntimeError("call add_adapter() before export")
        from .export import export_checkpoint
        output = Path(path).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="ternarypeft-export-", dir=output.parent) as temp:
            self.save_adapter(temp)
            return export_checkpoint(Path(temp), self.config_path, Path(prism_root), output)
