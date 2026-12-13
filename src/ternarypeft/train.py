# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import torch
from torch.nn.utils import clip_grad_norm_

from .bonsai_runtime import MODEL, MODEL_REVISION, PackedEmbedding, PackedLinear, load_model, set_unpack_groups_per_chunk
from .activation_cache import FrozenPrefixActivationCache
from .checkpoint import load_training_checkpoint, save_checkpoint
from .data import encode_target_only, load_jsonl
from .losses import (causal_token_cross_entropy, group_cross_entropy, masked_kl_divergence,
                     tokenizer_target_groups, weighted_token_vector)
from .sampling import iter_cycled_indices


def loss_components(logits: torch.Tensor, input_ids: torch.Tensor, labels: torch.Tensor,
                    tokenizer, target_text: str) -> dict:
    """Report character-aligned target group losses after the causal shift."""
    target_start = int(torch.nonzero(labels[0] != -100, as_tuple=False)[0].item())
    observed = input_ids[0, target_start:].tolist()
    shares = tokenizer_target_groups(tokenizer, target_text, observed)
    valid = labels[:, 1:] != -100
    all_loss = causal_token_cross_entropy(logits, labels)
    grouped = group_cross_entropy(logits, labels, shares)
    out = {"loss_all": float(all_loss.detach().cpu()), "token_count_all": int(valid.sum().item())}
    for name, (value, mass) in grouped.items():
        out[f"loss_{name}"] = float(value.detach().cpu()) if value is not None else None
        out[f"token_mass_{name}"] = mass
    return out


@torch.inference_mode()
def evaluate(model, tokenizer, encoded, activation_cache=None) -> dict:
    model.eval()
    totals: dict[str, float] = {}
    counts: dict[str, int] = {}
    for example, token_ids, labels in encoded:
        input_ids = torch.tensor([token_ids], dtype=torch.long, device="cuda")
        target = torch.tensor([labels], dtype=torch.long, device="cuda")
        if activation_cache is None:
            result = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), labels=target, use_cache=False)
        else:
            hidden = activation_cache.get(example.example_id, token_ids, device="cuda")
            result = model(inputs_embeds=hidden, attention_mask=torch.ones_like(input_ids), labels=target, use_cache=False)
        pieces = loss_components(result.logits, input_ids, target, tokenizer, example.target)
        for key, value in pieces.items():
            if key.startswith("loss_") and value is not None:
                group = key.removeprefix("loss_")
                count = pieces["token_count_all"] if group == "all" else pieces["token_mass_" + group]
                totals[key] = totals.get(key, 0.0) + value * count
                counts[key] = counts.get(key, 0) + count
        del result, input_ids, target
    return {key: totals[key] / counts[key] for key in totals} | {
        ("token_count_all" if key == "loss_all" else key.replace("loss_", "token_mass_")): count
        for key, count in counts.items()
    }


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def probe_fused_adamw() -> tuple[bool, str | None]:
    """Exercise one tiny CUDA fused step before trusting the optimizer path."""
    parameter = torch.nn.Parameter(torch.ones(1, device="cuda"))
    optimizer = torch.optim.AdamW([parameter], lr=1e-4, fused=True)
    parameter.grad = torch.ones_like(parameter)
    try:
        optimizer.step()
        torch.cuda.synchronize()
        return True, None
    except (RuntimeError, NotImplementedError) as exc:
        return False, str(exc)


def trim_jsonl_to_step(path: Path, step: int) -> None:
    """Discard journal records newer than the last complete checkpoint."""
    if not path.is_file():
        return
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        record = json.loads(line)
        if int(record.get("step", -1)) <= step:
            kept.append(json.dumps(record, ensure_ascii=False))
    temp = path.with_suffix(path.suffix + ".resume.tmp")
    with temp.open("w", encoding="utf-8") as stream:
        stream.write("\n".join(kept) + ("\n" if kept else ""))
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Teacher-forced LoRA training for the audited Bonsai PTQ1_0 runtime")
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=13027)
    parser.add_argument("--resume")
    parser.add_argument("--validation-dataset")
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--token-weights-json", help="Optional JSON map of text/open_tag/emotion_label/close_tag/terminal weights")
    parser.add_argument("--kl-coefficient", type=float, default=0.0,
                        help="Optional same-context KL penalty to the frozen base model; default 0")
    parser.add_argument("--activation-cache-dir", help="Opt-in disk cache for the frozen prefix")
    parser.add_argument("--offload-prefix", action="store_true",
                        help="With activation cache, move frozen embeddings/prefix blocks to CPU after cache build")
    parser.add_argument("--skip-prefix-load", action="store_true",
                        help="Load only the trainable suffix on GPU; requires a complete prebuilt activation cache")
    parser.add_argument("--fused-adamw", action="store_true", help="Use PyTorch fused AdamW where supported")
    parser.add_argument("--gradient-checkpointing", action="store_true",
                        help="Enable the model's native gradient checkpointing if supported")
    parser.add_argument("--unpack-groups-per-chunk", type=int, default=8,
                        help="Number of 128-value PTQ1_0 groups materialized per BF16 restoration chunk")
    args = parser.parse_args()
    if args.steps < 1 or args.save_every < 1 or args.eval_every < 1 or args.kl_coefficient < 0 or args.unpack_groups_per_chunk < 1:
        parser.error("steps, save-every, eval-every must be positive and KL coefficient non-negative")
    torch.manual_seed(args.seed); random.seed(args.seed)
    set_unpack_groups_per_chunk(args.unpack_groups_per_chunk)
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    token_group_weights = json.loads(Path(args.token_weights_json).read_text(encoding="utf-8")) if args.token_weights_json else None
    Path(args.output).mkdir(parents=True, exist_ok=True)
    lora = config["lora"]
    model, tokenizer, trainable, _ = load_model(
        os.environ["TERNARYPEFT_CONFIG"], rank=int(lora["rank"]), alpha=int(lora["alpha"]),
        target_last_blocks=int(lora["target_last_blocks"]), target_modules=tuple(lora["target_modules"]),
        tokenizer_path=os.environ.get("TERNARYPEFT_TOKENIZER_PATH"),
        skip_prefix_layers=-1 if args.skip_prefix_load else 0,
    )
    examples = load_jsonl(args.dataset)
    encoded = [(example, *encode_target_only(tokenizer, example, args.max_length)) for example in examples]
    validation = []
    if args.validation_dataset:
        val_examples = load_jsonl(args.validation_dataset)
        validation = [(example, *encode_target_only(tokenizer, example, args.max_length)) for example in val_examples]
    if args.offload_prefix and not args.activation_cache_dir:
        parser.error("--offload-prefix requires --activation-cache-dir")
    if args.skip_prefix_load and not args.activation_cache_dir:
        parser.error("--skip-prefix-load requires --activation-cache-dir")
    optimizer_options = {"lr": args.learning_rate}
    use_fused_adamw = False
    if args.fused_adamw:
        try:
            use_fused_adamw, probe_error = probe_fused_adamw()
        except (TypeError, RuntimeError, NotImplementedError) as exc:
            probe_error = str(exc)
            use_fused_adamw = False
        if not use_fused_adamw:
            print(json.dumps({"warning": "fused AdamW smoke failed; using standard AdamW", "reason": probe_error}), flush=True)
    optimizer = torch.optim.AdamW(trainable, fused=use_fused_adamw, **optimizer_options)
    start_step = 0
    dataset_hash = hashlib.sha256(Path(args.dataset).read_bytes()).hexdigest()
    val_hash = hashlib.sha256(Path(args.validation_dataset).read_bytes()).hexdigest() if args.validation_dataset else None
    model_path = Path(os.environ["TERNARYPEFT_BASE_GGUF"])
    base_hash = sha256_file(model_path)
    run_config = {
        "format_version": 1,
        "base_model_sha256": base_hash,
        "model_revision": MODEL_REVISION,
        "trainer_config": config,
        "dataset_sha256": dataset_hash,
        "validation_dataset_sha256": val_hash,
        "optimizer": {"name": "AdamW", "lr": args.learning_rate, "betas": [0.9, 0.999], "eps": 1e-8},
        "seed": args.seed,
        "max_length": args.max_length,
        "token_group_weights": token_group_weights,
        "kl_coefficient": args.kl_coefficient,
        "scheduler": None,
        "activation_cache_dir": str(Path(args.activation_cache_dir).resolve()) if args.activation_cache_dir else None,
        "offload_prefix": args.offload_prefix,
        "fused_adamw": use_fused_adamw,
        "gradient_checkpointing": args.gradient_checkpointing,
        "unpack_groups_per_chunk": args.unpack_groups_per_chunk,
    }
    run_config_hash = hashlib.sha256(json.dumps(run_config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    activation_cache = None
    cache_stats = None
    if args.gradient_checkpointing:
        enable = getattr(model, "gradient_checkpointing_enable", None)
        if enable is None:
            parser.error("this Transformers model does not expose gradient_checkpointing_enable()")
        enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if args.activation_cache_dir:
        tokenizer_data = {
            "vocab": tokenizer.get_vocab(),
            "special_tokens_map": tokenizer.special_tokens_map,
            "chat_template": getattr(tokenizer, "chat_template", None),
        }
        tokenizer_fingerprint = hashlib.sha256(json.dumps(
            tokenizer_data, sort_keys=True, ensure_ascii=False, default=str,
            separators=(",", ":")).encode("utf-8")).hexdigest()
        template_fingerprint = hashlib.sha256(str(getattr(tokenizer, "chat_template", "")).encode("utf-8")).hexdigest()
        prefix_layers = len(model.model.layers) - int(lora["target_last_blocks"])
        activation_cache = FrozenPrefixActivationCache(
            model, args.activation_cache_dir, prefix_layers=prefix_layers,
            base_model_sha256=base_hash, tokenizer_fingerprint=tokenizer_fingerprint,
            template_fingerprint=template_fingerprint, dtype=torch.bfloat16,
        )
        if args.skip_prefix_load:
            cache_started = time.perf_counter()
            cache_stats = activation_cache.verify(encoded + validation)
            cache_stats["cache_read_verify_seconds"] = time.perf_counter() - cache_started
            cache_stats = activation_cache.activate()
        else:
            cache_stats = activation_cache.build(encoded + validation, device="cuda")
            cache_stats = activation_cache.activate(offload_prefix=args.offload_prefix)
    if args.resume:
        resume_path = Path(args.resume)
        meta = load_training_checkpoint(model, optimizer, resume_path, expected_run_config=run_config)
        start_step = int(meta["step"])
        trim_jsonl_to_step(Path(args.output) / "steps.jsonl", start_step)
        trim_jsonl_to_step(Path(args.output) / "validation.jsonl", start_step)
    if validation:
        before_eval = evaluate(model, tokenizer, validation, activation_cache)
        with (Path(args.output) / "validation.jsonl").open("a", encoding="utf-8") as journal:
            journal.write(json.dumps({"step": start_step, "dataset_sha256": val_hash, **before_eval}, ensure_ascii=False) + "\n")
        model.train()
    adapter_config = {
        "base_model_name_or_path": "prism-ml/Ternary-Bonsai-2.5-27B-GGUF",
        "revision": MODEL_REVISION, "base_model_sha256": base_hash,
        "peft_type": "LORA", "task_type": "CAUSAL_LM",
        "r": int(lora["rank"]), "lora_alpha": int(lora["alpha"]), "lora_dropout": float(lora.get("dropout", 0)),
        "target_modules": list(lora["target_modules"]), "bias": "none", "fan_in_fan_out": False,
        "inference_mode": True, "modules_to_save": None, "init_lora_weights": True,
        "use_rslora": False, "rank_pattern": {}, "alpha_pattern": {},
    }
    target_tokens_total = 0
    step_times: list[float] = []
    # Build the same deterministic epoch permutations when resuming so the
    # data position follows optimizer step, without storing a separate cursor.
    sample_stream = iter_cycled_indices(len(encoded), start_step + args.steps, args.seed + 1)
    for _ in range(start_step):
        next(sample_stream)
    for step in range(start_step + 1, start_step + args.steps + 1):
        sampler_epoch, sampler_position, example_index = next(sample_stream)
        example, token_ids, labels = encoded[example_index]
        input_ids = torch.tensor([token_ids], dtype=torch.long, device="cuda")
        target = torch.tensor([labels], dtype=torch.long, device="cuda")
        # Training is unpadded and uses one complete sequence per step. Masking
        # tokens by equality with pad_token_id can hide a real EOS/EOT token
        # when a tokenizer aliases its padding ID to a terminal ID. There are
        # no padding positions here, so every input position is attended.
        attention = torch.ones_like(input_ids)
        target_tokens = int((target != -100).sum().item())
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(); started = time.perf_counter()
        phase_start = time.perf_counter()
        if activation_cache is None:
            result = model(input_ids=input_ids, attention_mask=attention, labels=target, use_cache=False)
        else:
            hidden = activation_cache.get(example.example_id, token_ids, device="cuda")
            result = model(inputs_embeds=hidden, attention_mask=attention, labels=target, use_cache=False)
        torch.cuda.synchronize(); forward_seconds = time.perf_counter() - phase_start
        loss = result.loss
        target_start = int(torch.nonzero(target[0] != -100, as_tuple=False)[0].item())
        shares = tokenizer_target_groups(tokenizer, example.target, input_ids[0, target_start:].tolist())
        if token_group_weights is not None:
            target_weights = weighted_token_vector(shares, token_group_weights,
                                                   device=target.device, dtype=result.logits.dtype)
            full_weights = torch.ones_like(target, dtype=result.logits.dtype)
            full_weights[0, target_start:] = target_weights
            loss = causal_token_cross_entropy(result.logits, target, full_weights)
        kl_value = None
        if args.kl_coefficient:
            adapter_scales = [(module, module.scale) for module in model.modules()
                              if isinstance(module, PackedLinear) and module.rank]
            try:
                for module, _ in adapter_scales:
                    module.scale = 0.0
                with torch.no_grad():
                    if activation_cache is None:
                        base_result = model(input_ids=input_ids, attention_mask=attention, labels=target, use_cache=False)
                    else:
                        base_result = model(inputs_embeds=hidden, attention_mask=attention, labels=target, use_cache=False)
                    kl_value = masked_kl_divergence(result.logits, base_result.logits, target)
            finally:
                for module, scale in adapter_scales:
                    module.scale = scale
            loss = loss + args.kl_coefficient * kl_value
        pieces = loss_components(result.logits, input_ids, target, tokenizer, example.target)
        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at step {step}")
        phase_start = time.perf_counter()
        loss.backward()
        torch.cuda.synchronize(); backward_seconds = time.perf_counter() - phase_start
        grad_norm = clip_grad_norm_(trainable, 1.0)
        before_update = [param.detach().clone() for param in trainable]
        phase_start = time.perf_counter()
        optimizer.step()
        torch.cuda.synchronize(); optimizer_seconds = time.perf_counter() - phase_start
        update_norm = torch.sqrt(sum(torch.sum((param.detach() - before).float() ** 2)
                                     for param, before in zip(trainable, before_update)))
        adapter_norm = torch.sqrt(sum(torch.sum(param.detach().float() ** 2) for param in trainable))
        del before_update
        torch.cuda.synchronize(); elapsed = time.perf_counter() - started
        step_times.append(elapsed); target_tokens_total += target_tokens
        metadata = {
            "step": step, "loss": float(loss.detach().cpu()), "grad_norm": float(grad_norm.detach().cpu()),
            "step_seconds": elapsed, "supervised_tokens": target_tokens,
            "forward_seconds": forward_seconds, "backward_seconds": backward_seconds,
            "optimizer_step_seconds": optimizer_seconds,
            "loss_components": pieces,
            "sampler": {"epoch": sampler_epoch, "position": sampler_position,
                        "example_index": example_index, "dataset_size": len(encoded),
                        "seed": args.seed + 1},
            "dataset_sha256": dataset_hash, "example_id": example.example_id,
            "gradient_norm": float(grad_norm.detach().cpu()),
            "adapter_update_norm": float(update_norm.detach().cpu()),
            "adapter_parameter_norm": float(adapter_norm.detach().cpu()),
            "token_group_weights": token_group_weights,
            "kl_coefficient": args.kl_coefficient,
            "kl_loss": float(kl_value.detach().cpu()) if kl_value is not None else None,
            "run_config_sha256": run_config_hash,
            "model_revision": MODEL_REVISION, "model_file": MODEL.name,
            "gpu": torch.cuda.get_device_name(0), "peak_vram_bytes": torch.cuda.max_memory_allocated(),
            "memory": {
                "allocated_bytes": torch.cuda.memory_allocated(),
                "reserved_bytes": torch.cuda.memory_reserved(),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "device_free_total_bytes": list(torch.cuda.mem_get_info()),
                "adapter_parameter_bytes": sum(p.numel() * p.element_size() for p in trainable),
                "optimizer_state_bytes": sum(v.numel() * v.element_size() for state in optimizer.state.values()
                                              for v in state.values() if isinstance(v, torch.Tensor)),
                "activation_cache_bytes": cache_stats["activation_cache_bytes"] if cache_stats else 0,
                "packed_weight_buffer_bytes": sum(buffer.numel() * buffer.element_size()
                                                   for module in model.modules()
                                                   if isinstance(module, (PackedLinear, PackedEmbedding))
                                                   for buffer in (module.packed, module.scales, module.biases, module.signs)),
            },
            "torch_version": torch.__version__, "transformers_version": __import__("transformers").__version__,
        }
        (Path(args.output) / "steps.jsonl").parent.mkdir(parents=True, exist_ok=True)
        with (Path(args.output) / "steps.jsonl").open("a", encoding="utf-8") as journal:
            journal.write(json.dumps(metadata, ensure_ascii=False) + "\n"); journal.flush(); os.fsync(journal.fileno())
        print(json.dumps(metadata, ensure_ascii=False), flush=True)
        if step % args.save_every == 0 or step == start_step + args.steps:
            checkpoint_dir = Path(args.output) / "checkpoints" / f"checkpoint-{step:05d}"
            save_checkpoint(model, optimizer, checkpoint_dir, metadata, adapter_config,
                            run_config=run_config)
            print(f"checkpoint_saved={checkpoint_dir}", flush=True)
        if validation and (step % args.eval_every == 0 or step == start_step + args.steps):
            val_metrics = evaluate(model, tokenizer, validation, activation_cache)
            entry = {"step": step, "dataset_sha256": val_hash, **val_metrics}
            with (Path(args.output) / "validation.jsonl").open("a", encoding="utf-8") as journal:
                journal.write(json.dumps(entry, ensure_ascii=False) + "\n"); journal.flush(); os.fsync(journal.fileno())
            print(json.dumps({"validation": entry}, ensure_ascii=False), flush=True)
            model.train()
    summary = {
        "status": "teacher_forced_training_complete", "steps": args.steps,
        "first_step": start_step + 1, "last_step": start_step + args.steps,
        "examples": len(examples), "dataset_sha256": dataset_hash,
        "validation_examples": len(validation), "validation_dataset_sha256": val_hash,
        "mean_step_seconds": sum(step_times) / len(step_times),
        "supervised_tokens": target_tokens_total,
        "mean_supervised_tokens_per_second": target_tokens_total / sum(step_times),
        "peak_vram_bytes": torch.cuda.max_memory_allocated(), "gpu": torch.cuda.get_device_name(0),
        "activation_cache": cache_stats,
    }
    Path(args.output, "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
