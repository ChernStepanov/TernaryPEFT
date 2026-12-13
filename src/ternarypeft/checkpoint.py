# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import hashlib
import os
import random
import shutil
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import load_file, save_file

from .bonsai_runtime import PackedLinear


def adapter_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    state: dict[str, torch.Tensor] = {}
    for name, module in model.named_modules():
        if isinstance(module, PackedLinear) and module.rank:
            state[f"base_model.model.{name}.lora_A.weight"] = module.A.weight.detach().cpu().contiguous()
            state[f"base_model.model.{name}.lora_B.weight"] = module.B.weight.detach().cpu().contiguous()
    return state


def save_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer, directory: str | Path,
                    metadata: dict[str, Any], adapter_config: dict[str, Any], *,
                    scheduler: Any | None = None, run_config: dict[str, Any] | None = None) -> Path:
    directory = Path(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    if directory.exists():
        raise FileExistsError(f"refusing to overwrite immutable checkpoint: {directory}")
    temp = Path(tempfile.mkdtemp(prefix=f".{directory.name}.tmp-", dir=directory.parent))
    try:
        save_file(adapter_state(model), str(temp / "adapter_model.safetensors"))
        _write_json(temp / "adapter_config.json", adapter_config)
        _torch_save_fsynced(optimizer.state_dict(), temp / "optimizer_state.pt")
        scheduler_state = scheduler.state_dict() if scheduler is not None else None
        _torch_save_fsynced(scheduler_state, temp / "scheduler_state.pt")
        _write_json(temp / "training_state.json", metadata)
        _write_json(temp / "run_config.json", run_config or {})
        python_rng, numpy_rng = _capture_python_rng()
        _write_json(temp / "rng_state.json", {"python": python_rng, "numpy": numpy_rng})
        rng_tensors = {"torch_cpu": torch.get_rng_state().cpu().contiguous()}
        if torch.cuda.is_available():
            rng_tensors.update({f"cuda_{i}": state.cpu().contiguous()
                                for i, state in enumerate(torch.cuda.get_rng_state_all())})
        save_file(rng_tensors, str(temp / "rng_state.safetensors"))
        files = {}
        for path in sorted(temp.iterdir()):
            _fsync_file(path)
            files[path.name] = _sha256(path)
        _write_json(temp / "checkpoint-manifest.json", {
            "format_version": 1,
            "step": int(metadata.get("step", -1)),
            "files": files,
        })
        _fsync_directory(temp)
        os.replace(temp, directory)
        _fsync_directory(directory.parent)
    except Exception:
        shutil.rmtree(temp, ignore_errors=True)
        raise
    return directory


def _write_json(path: Path, value: Any) -> None:
    with path.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def _torch_save_fsynced(value: Any, path: Path) -> None:
    with path.open("wb") as stream:
        torch.save(value, stream)
        stream.flush()
        os.fsync(stream.fileno())


def _fsync_file(path: Path) -> None:
    with path.open("rb") as stream:
        os.fsync(stream.fileno())


def _fsync_directory(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _capture_python_rng() -> tuple[list, dict]:
    py = random.getstate()
    python_state = [py[0], list(py[1]), py[2]]
    np_state = np.random.get_state()
    numpy_state = {"algorithm": np_state[0], "keys": np_state[1].tolist(),
                   "position": int(np_state[2]), "has_gauss": int(np_state[3]),
                   "cached_gaussian": float(np_state[4])}
    return python_state, numpy_state


def validate_checkpoint(directory: str | Path) -> dict[str, Any]:
    directory = Path(directory)
    manifest_path = directory / "checkpoint-manifest.json"
    if not directory.is_dir() or not manifest_path.is_file():
        raise ValueError(f"not a complete TernaryPEFT checkpoint: {directory}")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format_version") != 1 or not isinstance(manifest.get("files"), dict):
            raise ValueError("unsupported checkpoint manifest")
        for name, digest in manifest["files"].items():
            path = directory / name
            if not path.is_file() or _sha256(path) != digest:
                raise ValueError(f"checkpoint file missing or corrupt: {name}")
        required = {"adapter_model.safetensors", "adapter_config.json", "optimizer_state.pt",
                    "scheduler_state.pt", "training_state.json", "run_config.json",
                    "rng_state.json", "rng_state.safetensors"}
        if set(manifest["files"]) != required:
            raise ValueError("checkpoint file list does not match the supported format")
        return manifest
    except (OSError, json.JSONDecodeError, KeyError, TypeError) as exc:
        raise ValueError(f"invalid checkpoint manifest: {directory}") from exc


def restore_rng_state(directory: str | Path) -> None:
    directory = Path(directory)
    state = json.loads((directory / "rng_state.json").read_text(encoding="utf-8"))
    python = state["python"]
    random.setstate((int(python[0]), tuple(int(x) for x in python[1]), python[2]))
    np_state = state["numpy"]
    np.random.set_state((np_state["algorithm"], np.asarray(np_state["keys"], dtype=np.uint32),
                         int(np_state["position"]), int(np_state["has_gauss"]),
                         float(np_state["cached_gaussian"])))
    tensors = load_file(str(directory / "rng_state.safetensors"), device="cpu")
    torch.set_rng_state(tensors["torch_cpu"])
    cuda_keys = sorted((key for key in tensors if key.startswith("cuda_")),
                       key=lambda key: int(key.removeprefix("cuda_")))
    cuda_states = [tensors[key] for key in cuda_keys]
    if cuda_states and torch.cuda.is_available():
        if len(cuda_states) != torch.cuda.device_count():
            raise ValueError("checkpoint CUDA RNG state does not match the visible GPU count")
        torch.cuda.set_rng_state_all(cuda_states)


def load_training_checkpoint(model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                             directory: str | Path, *, scheduler: Any | None = None,
                             expected_run_config: dict[str, Any] | None = None) -> dict[str, Any]:
    directory = Path(directory)
    validate_checkpoint(directory)
    saved_config = json.loads((directory / "run_config.json").read_text(encoding="utf-8"))
    if expected_run_config is not None and saved_config != expected_run_config:
        raise ValueError("resume configuration differs from the saved checkpoint configuration")
    load_adapter(model, directory)
    optimizer_state = torch.load(directory / "optimizer_state.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(optimizer_state)
    scheduler_state = torch.load(directory / "scheduler_state.pt", map_location="cpu", weights_only=True)
    if scheduler is not None:
        if scheduler_state is None:
            raise ValueError("checkpoint has no scheduler state")
        scheduler.load_state_dict(scheduler_state)
    elif scheduler_state is not None:
        raise ValueError("checkpoint contains scheduler state but no scheduler was supplied")
    restore_rng_state(directory)
    return json.loads((directory / "training_state.json").read_text(encoding="utf-8"))


def load_adapter(model: torch.nn.Module, path: str | Path) -> int:
    path = Path(path)
    weight_path = path if path.is_file() else path / "adapter_model.safetensors"
    if not weight_path.is_file():
        raise FileNotFoundError(f"adapter weights not found: {weight_path}")
    if not path.is_file() and (path / "checkpoint-manifest.json").is_file():
        validate_checkpoint(path)
    state = load_file(str(weight_path), device="cpu")
    expected = adapter_state(model)
    missing, extra = set(expected) - set(state), set(state) - set(expected)
    if missing or extra:
        raise ValueError(f"adapter key mismatch; missing={sorted(missing)}, unexpected={sorted(extra)}")
    with torch.no_grad():
        for key, target in expected.items():
            source = state[key]
            if source.shape != target.shape:
                raise ValueError(f"adapter tensor shape mismatch for {key}: {tuple(source.shape)} != {tuple(target.shape)}")
        for name, module in model.named_modules():
            if not isinstance(module, PackedLinear) or not module.rank:
                continue
            for suffix, layer in (("lora_A.weight", module.A), ("lora_B.weight", module.B)):
                key = f"base_model.model.{name}.{suffix}"
                layer.weight.copy_(state[key].to(device=layer.weight.device, dtype=layer.weight.dtype))
    return len(expected)
