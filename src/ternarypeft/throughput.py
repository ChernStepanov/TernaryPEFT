# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import torch

from .bonsai_runtime import load_model


def timed(fn):
    torch.cuda.synchronize(); start = time.perf_counter(); result = fn(); torch.cuda.synchronize()
    return result, time.perf_counter() - start


def main() -> None:
    parser = argparse.ArgumentParser(description="Measure teacher-forced training phases; no generation")
    parser.add_argument("--config", required=True)
    parser.add_argument("--lengths", default="128,256,512,1024")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    lora = config["lora"]
    model, tokenizer, trainable, _ = load_model(
        os.environ["TERNARYPEFT_CONFIG"], rank=int(lora["rank"]), alpha=int(lora["alpha"]),
        target_last_blocks=int(lora["target_last_blocks"]), target_modules=tuple(lora["target_modules"]),
        tokenizer_path=os.environ.get("TERNARYPEFT_TOKENIZER_PATH"),
    )
    optimizer = torch.optim.AdamW(trainable, lr=float(lora["default_learning_rate"]))
    rows = []
    for length in [int(x) for x in args.lengths.split(",")]:
        if length < 2: raise ValueError("length must be >= 2")
        torch.manual_seed(4481 + length)
        ids = torch.randint(0, tokenizer.vocab_size, (1, length), device="cuda", dtype=torch.long)
        labels = ids.clone()
        attention = torch.ones_like(ids)
        phases = {}
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
        try:
            with torch.no_grad():
                (_, phases["forward_seconds"]) = timed(lambda: model(input_ids=ids, attention_mask=attention, labels=labels, use_cache=False).loss)
            phases["forward_peak_vram_bytes"] = torch.cuda.max_memory_allocated()
            optimizer.zero_grad(set_to_none=True); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
            result, phases["forward_for_backward_seconds"] = timed(lambda: model(input_ids=ids, attention_mask=attention, labels=labels, use_cache=False))
            torch.cuda.reset_peak_memory_stats()
            _, phases["backward_seconds"] = timed(lambda: result.loss.backward())
            phases["backward_peak_vram_bytes"] = torch.cuda.max_memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            _, phases["optimizer_step_seconds"] = timed(optimizer.step)
            phases["optimizer_peak_vram_bytes"] = torch.cuda.max_memory_allocated()
            phases["loss"] = float(result.loss.detach().cpu())
            phases["forward_tokens_per_second"] = length / phases["forward_seconds"]
            phases["train_tokens_per_second"] = length / (phases["forward_for_backward_seconds"] + phases["backward_seconds"] + phases["optimizer_step_seconds"])
            phases["status"] = "ok"
        except torch.cuda.OutOfMemoryError as exc:
            phases = {"status": "oom", "error": str(exc), "sequence_length": length}
            optimizer.zero_grad(set_to_none=True); torch.cuda.empty_cache()
        rows.append({"sequence_length": length, **phases})
        print(json.dumps(rows[-1]), flush=True)
        if phases.get("status") == "ok":
            optimizer.zero_grad(set_to_none=True)
            del result
            torch.cuda.empty_cache()
    report = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "results": rows,
              "note": "Training throughput only; no autoregressive Torch decoding was run."}
    path = Path(args.output); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__": main()
