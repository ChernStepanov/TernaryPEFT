# SPDX-License-Identifier: Apache-2.0
"""Per-sequence frozen-prefix activation cache for last-block adaptation."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Iterable, Sequence

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file


class _PrefixCaptured(Exception):
    pass


def _canonical_hash(value: object) -> str:
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class FrozenPrefixActivationCache:
    """Store detached hidden states after a fixed prefix, one row per file.

    The cache is valid only for the exact base/tokenizer/template/prefix and
    input IDs recorded in its key. It is intentionally designed for frozen
    prefixes and fixed, unpadded examples with ``use_cache=False``.
    """

    FORMAT_VERSION = 1

    def __init__(self, model: torch.nn.Module, cache_dir: str | Path, *,
                 prefix_layers: int, base_model_sha256: str,
                 tokenizer_fingerprint: str, template_fingerprint: str,
                 dtype: torch.dtype = torch.bfloat16):
        self.model = model
        self.cache_dir = Path(cache_dir)
        self.layers = self._get_layers(model)
        self.prefix_layers = int(prefix_layers)
        if self.prefix_layers < 1 or self.prefix_layers >= len(self.layers):
            raise ValueError("prefix_layers must leave at least one trainable suffix layer")
        for layer_idx, layer in enumerate(self.layers[:self.prefix_layers]):
            if any(parameter.requires_grad for parameter in layer.parameters()):
                raise ValueError(f"frozen-prefix cache cannot include trainable layer {layer_idx}")
            for module in layer.modules():
                if isinstance(module, torch.nn.Dropout) and module.p > 0:
                    raise ValueError("frozen-prefix cache is invalid when prefix dropout is nonzero")
                attention_dropout = getattr(module, "attention_dropout", 0.0)
                if isinstance(attention_dropout, (float, int)) and attention_dropout > 0:
                    raise ValueError("frozen-prefix cache is invalid when prefix attention dropout is nonzero")
        self.dtype = dtype
        self.base_model_sha256 = base_model_sha256
        self.tokenizer_fingerprint = tokenizer_fingerprint
        self.template_fingerprint = template_fingerprint
        self.signature = {
            "format_version": self.FORMAT_VERSION,
            "base_model_sha256": base_model_sha256,
            "tokenizer_fingerprint": tokenizer_fingerprint,
            "template_fingerprint": template_fingerprint,
            "prefix_layers": self.prefix_layers,
            "dtype": str(dtype),
            "layer_types": list(getattr(getattr(model, "config", None), "layer_types", [])),
            "attention_mask": "all-one-unpadded-v1",
            "position_ids": "model-default-from-fixed-sequence-v1",
            "use_cache": False,
            "prefix_dropout": "must-be-zero",
        }
        self.fingerprint = _canonical_hash(self.signature)
        self.root = self.cache_dir / self.fingerprint
        self.root.mkdir(parents=True, exist_ok=True)
        self._prefix_output_is_tuple: bool | None = None
        self._records: dict[str, dict] = {}
        manifest_path = self.root / "cache-manifest.json"
        if manifest_path.exists():
            saved = json.loads(manifest_path.read_text(encoding="utf-8"))
            if saved.get("signature") != self.signature:
                raise ValueError("activation cache signature mismatch; use a new cache directory")
            self._prefix_output_is_tuple = saved.get("prefix_output_is_tuple")
            self._records = dict(saved.get("records", {}))
        else:
            self._write_manifest({"signature": self.signature, "fingerprint": self.fingerprint,
                                  "prefix_output_is_tuple": None, "records": {}})
        self.build_seconds = 0.0
        self.new_records = 0
        self.reused_records = 0
        self.enabled = False
        self.offloaded = False
        self._original_forwards: list[tuple[torch.nn.Module, object]] = []

    @staticmethod
    def _get_layers(model: torch.nn.Module):
        stack = getattr(getattr(model, "model", None), "layers", None)
        if stack is None:
            raise ValueError("activation caching requires a model.model.layers decoder stack")
        return stack

    def _row_key(self, example_id: str, token_ids: Sequence[int]) -> str:
        return _canonical_hash({"id": str(example_id), "token_ids": [int(x) for x in token_ids],
                                "attention_mask": [1] * len(token_ids),
                                "cache_fingerprint": self.fingerprint})

    def _record_path(self, example_id: str, token_ids: Sequence[int]) -> Path:
        return self.root / f"{self._row_key(example_id, token_ids)}.safetensors"

    def _write_manifest(self, value: dict) -> None:
        path = self.root / "cache-manifest.json"
        temp = path.with_suffix(".json.tmp")
        with temp.open("w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    def _save_manifest(self) -> None:
        self._write_manifest({"signature": self.signature, "fingerprint": self.fingerprint,
                              "prefix_output_is_tuple": self._prefix_output_is_tuple,
                              "records": self._records})

    def _valid_record(self, path: Path, row_key: str) -> bool:
        if not path.is_file():
            return False
        try:
            with safe_open(path, framework="pt", device="cpu") as reader:
                metadata = reader.metadata() or {}
                if metadata.get("fingerprint") != self.fingerprint or metadata.get("row_key") != row_key:
                    return False
                expected = self._records.get(row_key, {}).get("sha256")
                if not expected or self._sha256(path) != expected:
                    return False
                if reader.keys() != ["hidden"]:
                    return False
                tensor = reader.get_slice("hidden")
                shape = tensor.get_shape()
                dtype = tensor.get_dtype()
                dtype_names = {torch.bfloat16: "BF16", torch.float16: "F16", torch.float32: "F32"}
                expected_dtype = dtype_names.get(self.dtype, str(self.dtype).split(".")[-1].upper())
                return len(shape) == 3 and shape[0] == 1 and dtype == expected_dtype
        except Exception:
            return False

    @torch.no_grad()
    def build(self, encoded: Iterable[tuple], *, device: torch.device | str | None = None) -> dict:
        """Build missing rows from (example, token_ids, labels) tuples."""
        started = time.perf_counter()
        if device is None:
            device = next(self.model.parameters()).device
        boundary_layer = self.layers[self.prefix_layers - 1]
        was_training = self.model.training
        self.model.eval()
        try:
            for example, token_ids, _labels in encoded:
                path = self._record_path(example.example_id, token_ids)
                row_key = self._row_key(example.example_id, token_ids)
                if self._valid_record(path, row_key) and self._prefix_output_is_tuple is not None:
                    self.reused_records += 1
                    continue
                captured: dict[str, torch.Tensor] = {}

                def stop_after_prefix(_module, _args, output, _captured=captured):
                    output_is_tuple = isinstance(output, (tuple, list))
                    hidden = output[0] if isinstance(output, (tuple, list)) else output
                    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
                        raise TypeError("decoder prefix must return a rank-3 hidden-state tensor")
                    if self._prefix_output_is_tuple is None:
                        self._prefix_output_is_tuple = output_is_tuple
                    elif self._prefix_output_is_tuple != output_is_tuple:
                        raise TypeError("decoder prefix output container changed between cache rows")
                    _captured["hidden"] = hidden.detach().to(device="cpu", dtype=self.dtype).contiguous()
                    raise _PrefixCaptured()

                handle = boundary_layer.register_forward_hook(stop_after_prefix)
                ids = torch.tensor([list(map(int, token_ids))], dtype=torch.long, device=device)
                mask = torch.ones_like(ids)
                try:
                    self.model(input_ids=ids, attention_mask=mask, use_cache=False)
                except _PrefixCaptured:
                    pass
                finally:
                    handle.remove()
                    del ids, mask
                hidden = captured.get("hidden")
                if hidden is None or hidden.shape[1] != len(token_ids):
                    raise RuntimeError(f"prefix output was not captured for {example.example_id}")
                temp = path.with_suffix(".safetensors.tmp")
                save_file({"hidden": hidden}, str(temp), metadata={
                    "fingerprint": self.fingerprint, "row_key": row_key,
                    "example_id": str(example.example_id),
                })
                os.replace(temp, path)
                self._records[row_key] = {"file": path.name, "sha256": self._sha256(path),
                                          "bytes": path.stat().st_size,
                                          "sequence_tokens": len(token_ids),
                                          "example_id": str(example.example_id)}
                self._save_manifest()
                self.new_records += 1
                del hidden, captured
        finally:
            if was_training:
                self.model.train()
        if self._prefix_output_is_tuple is not None:
            self._save_manifest()
        self.build_seconds += time.perf_counter() - started
        return self.stats()

    def get(self, example_id: str, token_ids: Sequence[int], *,
            device: torch.device | str, dtype: torch.dtype | None = None) -> torch.Tensor:
        path = self._record_path(example_id, token_ids)
        row_key = self._row_key(example_id, token_ids)
        if not self._valid_record(path, row_key):
            raise FileNotFoundError(f"no valid activation-cache record for {example_id}")
        hidden = load_file(str(path), device="cpu")["hidden"]
        if hidden.shape[1] != len(token_ids):
            raise ValueError(f"cached activation length does not match tokens for {example_id}")
        return hidden.to(device=device, dtype=dtype or self.dtype)

    def verify(self, encoded: Iterable[tuple]) -> dict:
        """Verify cache coverage and checksums for the requested token rows."""
        missing = []
        checked = 0
        for example, token_ids, _labels in encoded:
            checked += 1
            path = self._record_path(example.example_id, token_ids)
            if not self._valid_record(path, self._row_key(example.example_id, token_ids)):
                missing.append(str(example.example_id))
        if missing:
            raise RuntimeError("activation cache incomplete or corrupt for rows: " + ", ".join(missing[:20]))
        return {**self.stats(), "verified_rows": checked}

    def activate(self, *, offload_prefix: bool = False) -> dict:
        """Bypass frozen prefix layers; optionally move them and embeddings to CPU."""
        if self.enabled:
            raise RuntimeError("activation cache is already active")
        if self._prefix_output_is_tuple is None:
            raise RuntimeError("activation cache has no decoder output contract; build at least one row first")
        for layer_index, layer in enumerate(self.layers[:self.prefix_layers]):
            if any(parameter.requires_grad for parameter in layer.parameters()):
                raise RuntimeError(f"layer {layer_index} became trainable after cache construction")
        if offload_prefix:
            embeddings = getattr(getattr(self.model, "model", None), "embed_tokens", None)
            if embeddings is not None:
                embeddings.to("cpu")
            for layer in self.layers[:self.prefix_layers]:
                layer.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
            self.offloaded = True
        for layer in self.layers[:self.prefix_layers]:
            original = layer.forward

            def identity(hidden_states, *args, **kwargs):
                # Decoder implementations differ: Qwen3.5 returns a tensor,
                # while other Hugging Face layers return a tuple. Preserve the
                # observed forward contract so the next layer sees a tensor.
                if self._prefix_output_is_tuple:
                    return (hidden_states,)
                return hidden_states

            layer.forward = identity
            self._original_forwards.append((layer, original))
        self.enabled = True
        return self.stats()

    def disable(self) -> None:
        if self.offloaded:
            raise RuntimeError("cannot disable an offloaded cache without reloading the frozen prefix")
        for layer, forward in reversed(self._original_forwards):
            layer.forward = forward
        self._original_forwards.clear()
        self.enabled = False

    def stats(self) -> dict:
        files = [path for path in self.root.glob("*.safetensors") if path.is_file()]
        return {"fingerprint": self.fingerprint, "records": len(files),
                "activation_cache_bytes": sum(path.stat().st_size for path in files),
                "manifest_bytes": (self.root / "cache-manifest.json").stat().st_size,
                "build_seconds": self.build_seconds, "new_records": self.new_records,
                "reused_records": self.reused_records, "prefix_layers": self.prefix_layers,
                "offloaded": self.offloaded}

    def remove(self) -> dict:
        """Delete only this fingerprinted cache directory, after checking its path."""
        resolved_root = self.root.resolve()
        resolved_parent = self.cache_dir.resolve()
        if resolved_root.parent != resolved_parent or resolved_root == resolved_parent:
            raise RuntimeError("refusing to remove a cache outside its configured cache root")
        size = sum(path.stat().st_size for path in resolved_root.rglob("*") if path.is_file())
        shutil.rmtree(resolved_root)
        return {"removed": str(resolved_root), "bytes_removed": size}
