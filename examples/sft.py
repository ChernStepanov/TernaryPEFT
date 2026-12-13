# SPDX-License-Identifier: Apache-2.0
"""Minimal target-only SFT loop; run in the pinned Colab environment."""
import argparse
import json
from pathlib import Path

import torch

from ternarypeft import TernaryModel
from ternarypeft.data import encode_target_only, load_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--config", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--data", required=True, help="generic chat SFT JSONL")
    p.add_argument("--output", required=True)
    p.add_argument("--steps", type=int, default=10)
    args = p.parse_args()

    model = TernaryModel.from_gguf(args.model, config_path=args.config,
                                   tokenizer_path=args.tokenizer,
                                   cache_path=f"{args.output}/packed-cache.safetensors")
    selected = model.add_adapter(name="sft", rank=8, alpha=16,
                                 layers="last:4", targets=("gate_proj", "up_proj", "down_proj"))
    print(json.dumps(selected, indent=2))
    examples = load_jsonl(args.data)
    optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=5e-5)
    model.train()
    for step in range(args.steps):
        example = examples[step % len(examples)]
        ids, labels = encode_target_only(model.tokenizer, example, max_length=2048)
        input_ids = torch.tensor([ids], device="cuda", dtype=torch.long)
        target = torch.tensor([labels], device="cuda", dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        loss = model(input_ids=input_ids, labels=target, use_cache=False).loss
        loss.backward()
        optimizer.step()
        print(f"step={step + 1} loss={loss.item():.5f}", flush=True)
    out = Path(args.output)
    model.save_adapter(out / "adapter")
    model.export_adapter(out / "adapter.gguf", prism_root=Path(__import__("os").environ["TERNARYPEFT_PRISM_ROOT"]))


if __name__ == "__main__":
    main()
