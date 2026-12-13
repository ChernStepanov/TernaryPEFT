# SPDX-License-Identifier: Apache-2.0
#!/usr/bin/env python3
"""Direct-vs-activation-cache benchmark on the frozen M6 Y-only corpus."""
from __future__ import annotations

import hashlib
import json
import os
import random
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import psutil
import torch
from torch.nn.utils import clip_grad_norm_

from ternarypeft.activation_cache import FrozenPrefixActivationCache
from ternarypeft.bonsai_runtime import load_model
from ternarypeft.data import encode_target_only, load_jsonl
from ternarypeft.sampling import iter_cycled_indices


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def rss() -> int:
    return psutil.Process().memory_info().rss


class PeakRSS:
    def __init__(self):
        self.peak = rss()
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop_event.wait(0.1):
            self.peak = max(self.peak, rss())

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join()
        self.peak = max(self.peak, rss())


def tokenizer_fingerprints(tokenizer) -> tuple[str, str]:
    payload = {"vocab": tokenizer.get_vocab(), "special_tokens_map": tokenizer.special_tokens_map,
               "chat_template": getattr(tokenizer, "chat_template", None)}
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str,
                         separators=(",", ":")).encode("utf-8")
    template = hashlib.sha256(str(getattr(tokenizer, "chat_template", "")).encode()).hexdigest()
    return hashlib.sha256(encoded).hexdigest(), template


def set_adapter(params, values) -> None:
    with torch.no_grad():
        for p, value in zip(params, values):
            p.copy_(value)


def model_step(model, trainable, optimizer, row, cache=None, *, capture=False):
    example, token_ids, labels = row
    input_ids = torch.tensor([token_ids], dtype=torch.long, device="cuda")
    target = torch.tensor([labels], dtype=torch.long, device="cuda")
    mask = torch.ones_like(input_ids)
    optimizer.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    started = time.perf_counter()
    if cache is None:
        result = model(input_ids=input_ids, attention_mask=mask, labels=target, use_cache=False)
    else:
        hidden = cache.get(example.example_id, token_ids, device="cuda")
        result = model(inputs_embeds=hidden, attention_mask=mask, labels=target, use_cache=False)
    loss = result.loss
    logits = None
    if capture:
        prediction_positions = torch.nonzero(target[0, 1:] != -100, as_tuple=False).flatten()
        logits = result.logits[0, prediction_positions].detach().float().cpu()
    loss_value = float(loss.detach().cpu())
    loss.backward()
    gradients = [p.grad.detach().float().cpu().clone() for p in trainable] if capture else None
    clip_grad_norm_(trainable, 1.0)
    optimizer.step()
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    params = [p.detach().float().cpu().clone() for p in trainable] if capture else None
    del result, loss, input_ids, target, mask
    if cache is not None:
        del hidden
    return {"loss": loss_value, "step_seconds": elapsed, "logits": logits,
            "gradients": gradients, "params": params}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    out = Path(os.environ.get("M11_OUT", "/content/m11-results"))
    cache_dir = Path(os.environ.get("M11_CACHE", "/content/m11-activation-cache"))
    data_dir = root / "examples/m6-y-only"
    train_path = data_dir / "y-only-train.jsonl"
    val_path = data_dir / "y-only-validation.jsonl"
    manifest_path = data_dir / "y-only-manifest.json"
    expected_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sha256(train_path) != expected_manifest["splits"]["train"]["sha256"]:
        raise RuntimeError("frozen M6 Y-only training split hash mismatch")
    if sha256(val_path) != expected_manifest["splits"]["validation"]["sha256"]:
        raise RuntimeError("frozen M6 Y-only validation split hash mismatch")
    config = json.loads((root / "configs/bonsai-ptq1.json").read_text(encoding="utf-8"))
    lora = config["lora"]
    model_path = Path(os.environ["TERNARYPEFT_BASE_GGUF"])
    runtime = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
               "cuda": torch.version.cuda, "base_sha256": sha256(model_path),
               "manifest_sha256": sha256(manifest_path), "dataset_sha256": sha256(train_path),
               "physical_total_vram_bytes": torch.cuda.get_device_properties(0).total_memory,
               "initial_rss_bytes": rss()}
    print(json.dumps({"event": "runtime", **runtime}), flush=True)

    model, tokenizer, trainable, _ = load_model(
        os.environ["TERNARYPEFT_CONFIG"], rank=int(lora["rank"]), alpha=int(lora["alpha"]),
        target_last_blocks=int(lora["target_last_blocks"]),
        target_modules=tuple(lora["target_modules"]),
        tokenizer_path=os.environ.get("TERNARYPEFT_TOKENIZER_PATH"),
        packed_cache_path=os.environ.get("TERNARYPEFT_PACKED_CACHE"),
    )
    model.train()
    raw_train = [(ex, *encode_target_only(tokenizer, ex, 512)) for ex in load_jsonl(train_path)]
    raw_val = [(ex, *encode_target_only(tokenizer, ex, 512)) for ex in load_jsonl(val_path)]
    tokenizer_fp, template_fp = tokenizer_fingerprints(tokenizer)
    cache = FrozenPrefixActivationCache(
        model, cache_dir, prefix_layers=len(model.model.layers) - int(lora["target_last_blocks"]),
        base_model_sha256=sha256(model_path), tokenizer_fingerprint=tokenizer_fp,
        template_fingerprint=template_fp, dtype=torch.bfloat16,
    )

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        raise RuntimeError("tokenizer has no explicit pad token; refusing to synthesize fixed-length benchmark rows")
    candidates = [row for row in raw_train if len(row[1]) <= 128]
    if len(candidates) < 3:
        raise RuntimeError(f"only {len(candidates)} M6 rows fit 128 tokens; cannot run fixed-length suite without truncating targets")
    fixed_rows = []
    fixed_suite = []
    for length in (128, 256, 512, 1024):
        for idx, (example, token_ids, labels) in enumerate(candidates[:3]):
            n = length - len(token_ids)
            fixed_ids = list(token_ids) + [int(pad_id)] * n
            fixed_labels = list(labels) + [-100] * n
            fixed_example = SimpleNamespace(example_id=f"{example.example_id}@fixed{length}", target=example.target)
            fixed = (fixed_example, fixed_ids, fixed_labels)
            fixed_rows.append(fixed)
            fixed_suite.append({"length": length, "source_id": example.example_id,
                                "example_id": fixed_example.example_id,
                                "source_tokens": len(token_ids), "pad_tokens": n,
                                "target_tokens": sum(x != -100 for x in labels)})
    all_cache_rows = raw_train + raw_val + fixed_rows
    build_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    rss_before_build = rss()
    with PeakRSS() as build_ram:
        cache_stats = cache.build(all_cache_rows, device="cuda")
    torch.cuda.synchronize()
    cache_build_elapsed = time.perf_counter() - build_start
    cache_stats.update({"cache_build_wall_seconds": cache_build_elapsed,
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                        "rss_before_bytes": rss_before_build, "rss_after_bytes": rss(),
                        "peak_sampled_rss_bytes": build_ram.peak,
                        "fixed_sequences": fixed_suite,
                        "train_rows": len(raw_train), "validation_rows": len(raw_val)})
    print(json.dumps({"event": "cache_build_complete", **cache_stats}), flush=True)

    read_start = time.perf_counter()
    read_bytes = 0
    for example, ids, _labels in raw_train + raw_val + fixed_rows:
        path = cache._record_path(example.example_id, ids)
        read_bytes += path.stat().st_size
        _ = cache.get(example.example_id, ids, device="cuda")
    torch.cuda.synchronize()
    cache_read = {"rows": len(all_cache_rows), "bytes_read": read_bytes,
                  "wall_seconds": time.perf_counter() - read_start}
    cache_read["mean_ms_per_row"] = 1000 * cache_read["wall_seconds"] / max(1, len(all_cache_rows))
    print(json.dumps({"event": "cache_read_complete", **cache_read}), flush=True)

    # Matched single updates across multiple nonzero-loss samples and all four
    # required sequence lengths. Compare only supervised next-token logits to
    # avoid retaining 1024 x vocabulary tensors on device.
    initial = [p.detach().clone() for p in trainable]
    parity = []
    for length in (128, 256, 512, 1024):
        selected = [row for row in fixed_rows if len(row[1]) == length]
        for row in selected:
            set_adapter(trainable, initial)
            cache.disable() if cache.enabled else None
            opt_direct = torch.optim.AdamW(trainable, lr=5e-5)
            direct = model_step(model, trainable, opt_direct, row, capture=True)
            del opt_direct
            set_adapter(trainable, initial)
            cache.activate()
            opt_cache = torch.optim.AdamW(trainable, lr=5e-5)
            cached = model_step(model, trainable, opt_cache, row, cache=cache, capture=True)
            cache.disable()
            del opt_cache
            parity.append({"length": length, "example_id": row[0].example_id,
                           "direct_loss": direct["loss"], "cached_loss": cached["loss"],
                           "loss_abs_diff": abs(direct["loss"] - cached["loss"]),
                           "supervised_logits_max_abs_diff": float((direct["logits"] - cached["logits"]).abs().max()),
                           "gradient_max_abs_diff": max(float((a-b).abs().max()) for a,b in zip(direct["gradients"], cached["gradients"])),
                           "updated_adapter_max_abs_diff": max(float((a-b).abs().max()) for a,b in zip(direct["params"], cached["params"])),
                           "different_nonzero_loss": direct["loss"] != 0.0})
            print(json.dumps({"event": "parity_row", **parity[-1]}), flush=True)
    nonzero_losses = [row["direct_loss"] for row in parity if row["different_nonzero_loss"]]
    if len(nonzero_losses) != len(parity) or len({round(loss, 7) for loss in nonzero_losses}) < 2:
        raise RuntimeError("parity suite must contain multiple distinct, nonzero losses")

    # Two deterministic full epochs over the original 48 rows; cache build is
    # timed separately and reported in the amortized first-epoch total.
    def run_epochs(mode: str):
        set_adapter(trainable, initial)
        model.zero_grad(set_to_none=True)
        if mode == "cached":
            cache.activate(offload_prefix=True)
        else:
            cache.disable() if cache.enabled else None
        optimizer = torch.optim.AdamW(trainable, lr=5e-5)
        results = []
        for epoch in range(2):
            order = list(iter_cycled_indices(len(raw_train), len(raw_train), 8062027 + epoch))
            torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            rss_start = rss()
            start = time.perf_counter()
            losses = []
            with PeakRSS() as epoch_ram:
                for _epoch, _position, index in order:
                    result = model_step(model, trainable, optimizer, raw_train[index],
                                        cache=cache if mode == "cached" else None)
                    losses.append(result["loss"])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            results.append({"epoch": epoch + 1, "rows": len(raw_train), "seconds": elapsed,
                            "mean_loss": sum(losses) / len(losses),
                            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                            "rss_start_bytes": rss_start, "rss_end_bytes": rss(),
                            "peak_sampled_rss_bytes": epoch_ram.peak,
                            "supervised_tokens_per_second": sum(sum(x != -100 for x in raw_train[i][2])
                                                                for _e, _p, i in order) / elapsed})
            print(json.dumps({"event": "epoch_complete", "mode": mode, **results[-1]}), flush=True)
        final = [p.detach().float().cpu().clone() for p in trainable]
        optimizer.zero_grad(set_to_none=True)
        del optimizer
        if cache.enabled and not cache.offloaded:
            cache.disable()
        return results, final

    direct_epochs, direct_params = run_epochs("direct")
    cached_epochs, cached_params = run_epochs("cached")
    epoch_parameter_diff = max(float((a-b).abs().max()) for a,b in zip(direct_params, cached_params))
    report = {"status": "completed", "runtime": runtime,
              "corpus": {"train": str(train_path), "train_sha256": sha256(train_path),
                         "validation": str(val_path), "validation_sha256": sha256(val_path),
                         "train_rows": len(raw_train), "validation_rows": len(raw_val),
                         "m6_manifest_sha256": sha256(manifest_path)},
              "cache": cache_stats, "cache_read": cache_read,
              "fixed_length_update_parity": parity,
              "epoch_benchmark": {"direct": direct_epochs, "cached": cached_epochs,
                                  "cached_first_epoch_including_build_seconds": cache_build_elapsed + cached_epochs[0]["seconds"],
                                  "direct_final_vs_cached_final_adapter_max_abs_diff": epoch_parameter_diff},
              "limitations": ["cache build and training are timed separately; first-epoch amortized total adds them",
                              "fixed-length sequences preserve each source row and append ignored tokenizer pad IDs",
                              "cached epoch offloads prefix tensors to CPU after the full model load; the M6 cached positive control separately exercises new-process suffix-only load"]}
    out.mkdir(parents=True, exist_ok=True)
    (out / "cache-portability-probe.json").write_text(json.dumps([
        {"example_id": example.example_id, "token_ids": ids}
        for example, ids, _labels in raw_train[:3]], indent=2) + "\n", encoding="utf-8")
    (out / "activation-cache-benchmark.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"event": "benchmark_complete", "output": str(out / "activation-cache-benchmark.json"),
                      "direct_epochs": direct_epochs, "cached_epochs": cached_epochs,
                      "final_adapter_diff": epoch_parameter_diff}, indent=2), flush=True)


if __name__ == "__main__":
    main()
