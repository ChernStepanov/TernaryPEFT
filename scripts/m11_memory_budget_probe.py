# SPDX-License-Identifier: Apache-2.0
#!/usr/bin/env python3
"""One-step cached suffix training under a PyTorch allocator memory cap."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import torch

from ternarypeft.activation_cache import FrozenPrefixActivationCache
from ternarypeft.bonsai_runtime import load_model
from ternarypeft.data import encode_target_only, load_jsonl


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-gib", required=True, type=float)
    ap.add_argument("--cache", required=True, type=Path)
    ap.add_argument("--dataset", required=True, type=Path)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    total = torch.cuda.get_device_properties(0).total_memory
    fraction = min(1.0, args.budget_gib * (1024 ** 3) / total)
    torch.cuda.set_per_process_memory_fraction(fraction, 0)
    config = json.loads((Path(__file__).resolve().parents[1] / "configs/bonsai-ptq1.json").read_text())
    lora = config["lora"]
    model_path = Path(os.environ["TERNARYPEFT_BASE_GGUF"])
    started = time.perf_counter()
    row = None
    try:
        model, tokenizer, trainable, _ = load_model(
            os.environ["TERNARYPEFT_CONFIG"], rank=int(lora["rank"]), alpha=int(lora["alpha"]),
            target_last_blocks=int(lora["target_last_blocks"]),
            target_modules=tuple(lora["target_modules"]),
            tokenizer_path=os.environ.get("TERNARYPEFT_TOKENIZER_PATH"),
            skip_prefix_layers=-1,
        )
        example = load_jsonl(args.dataset)[0]
        ids, labels = encode_target_only(tokenizer, example, 512)
        payload = {"vocab": tokenizer.get_vocab(), "special_tokens_map": tokenizer.special_tokens_map,
                   "chat_template": getattr(tokenizer, "chat_template", None)}
        tok_fp = hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                           default=str, separators=(",", ":")).encode()).hexdigest()
        template_fp = hashlib.sha256(str(getattr(tokenizer, "chat_template", "")).encode()).hexdigest()
        cache = FrozenPrefixActivationCache(model, args.cache,
            prefix_layers=len(model.model.layers) - int(lora["target_last_blocks"]),
            base_model_sha256=sha256(model_path), tokenizer_fingerprint=tok_fp,
            template_fingerprint=template_fp, dtype=torch.bfloat16)
        cache.verify([(example, ids, labels)])
        cache.activate()
        input_ids = torch.tensor([ids], device="cuda")
        target = torch.tensor([labels], device="cuda")
        optimizer = torch.optim.AdamW(trainable, lr=5e-5)
        hidden = cache.get(example.example_id, ids, device="cuda")
        output = model(inputs_embeds=hidden, attention_mask=torch.ones_like(input_ids), labels=target, use_cache=False)
        loss = output.loss
        loss.backward()
        optimizer.step()
        torch.cuda.synchronize()
        row = {"status": "one_step_pass", "loss": float(loss.detach().cpu()),
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
               "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
               "allocated_bytes": torch.cuda.memory_allocated(),
               "reserved_bytes": torch.cuda.memory_reserved()}
    except Exception as exc:
        row = {"status": "failed", "exception": type(exc).__name__, "error": str(exc),
               "stage": "suffix_load_or_cached_one_step"}
    row.update({"budget_gib": args.budget_gib, "allocator_fraction": fraction,
                "physical_gpu": torch.cuda.get_device_name(0), "physical_total_vram_bytes": total,
                "allocator_cap_only": True, "elapsed_seconds": time.perf_counter() - started,
                "interpretation": "PyTorch per-process caching allocator cap; not a physical GPU capacity test"})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(row, indent=2) + "\n")
    print(json.dumps(row, indent=2), flush=True)
    if row["status"] != "one_step_pass":
        sys_exit = 2 if row["exception"] in ("OutOfMemoryError", "CUDAOutOfMemoryError") else 1
        raise SystemExit(sys_exit)


if __name__ == "__main__":
    main()
