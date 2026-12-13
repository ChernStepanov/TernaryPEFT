# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from .bonsai_runtime import load_model
from .checkpoint import load_adapter


def metrics(a: np.ndarray, b: np.ndarray) -> dict:
    a = np.asarray(a, dtype=np.float64).reshape(-1); b = np.asarray(b, dtype=np.float64).reshape(-1)
    d = a - b
    return {"mean_abs_error": float(np.mean(np.abs(d))), "max_abs_error": float(np.max(np.abs(d))),
            "relative_l2_error": float(np.linalg.norm(d) / max(np.linalg.norm(a), 1e-30)),
            "cosine_similarity": float(np.dot(a, b) / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30)),
            "finite": bool(np.isfinite(a).all() and np.isfinite(b).all())}


def log_probs(logits: np.ndarray) -> np.ndarray:
    shifted = logits.astype(np.float64) - np.max(logits, axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


def main() -> None:
    parser = argparse.ArgumentParser(description="Native-Prism teacher-forced differential suite; no generation")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--prompts", required=True, type=Path)
    parser.add_argument("--native-binary", default=os.environ.get("TERNARYPEFT_NATIVE_PARITY"), type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--min-sequences", type=int, default=10)
    parser.add_argument("--max-sequences", type=int, default=20)
    parser.add_argument("--min-token-positions", type=int, default=1000)
    parser.add_argument("--adapter")
    parser.add_argument("--checkpoint", help="load this Safetensors checkpoint into the Torch LoRA before comparison")
    args = parser.parse_args()
    if args.native_binary is None: parser.error("--native-binary or TERNARYPEFT_NATIVE_PARITY required")
    model_path = Path(os.environ["TERNARYPEFT_BASE_GGUF"])
    out = args.output.resolve(); ref_dir = out / ("reference-adapter" if args.adapter else "reference-base")
    ref_dir.mkdir(parents=True, exist_ok=True)
    cmd = [str(args.native_binary), str(model_path), str(args.prompts), str(ref_dir)]
    if args.adapter: cmd.append(args.adapter)
    print("reference command:", json.dumps(cmd), flush=True)
    subprocess.run(cmd, check=True, env=os.environ.copy())
    records = []
    with (ref_dir / "sequences.tsv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            records.append({**row, "length": int(row["length"]), "offset": int(row["offset"]),
                            "latency_ms": float(row["latency_ms"]),
                            "token_ids": [int(x) for x in row["token_ids"].split(",")]})
    total_positions = sum(x["length"] for x in records)
    if not args.min_sequences <= len(records) <= args.max_sequences:
        raise RuntimeError(f"expected {args.min_sequences}–{args.max_sequences} sequences, found {len(records)}")
    if total_positions < args.min_token_positions:
        raise RuntimeError(f"need at least {args.min_token_positions} positions, got {total_positions}")
    cfg = json.loads(args.config.read_text(encoding="utf-8")); lora = cfg["lora"]
    model, tokenizer, _, _ = load_model(os.environ["TERNARYPEFT_CONFIG"], rank=int(lora["rank"]), alpha=int(lora["alpha"]),
                                         target_last_blocks=int(lora["target_last_blocks"]),
                                         target_modules=tuple(lora["target_modules"]),
                                         tokenizer_path=os.environ.get("TERNARYPEFT_TOKENIZER_PATH"))
    if args.checkpoint:
        load_adapter(model, args.checkpoint)
    vocab = int(model.config.vocab_size)
    refs = np.memmap(ref_dir / "logits.f32", dtype=np.float32, mode="r", shape=(total_positions, vocab))
    torch_logits_path = ref_dir / "torch_logits.f32"
    rows = []; torch_ce_sum = 0.0; prism_ce_sum = 0.0; ce_count = 0; kl_sum = 0.0; kl_max = 0.0
    top1 = 0; top5 = 0; scored = 0; hf_tokenizer_mismatch = []
    started = time.perf_counter()
    with torch_logits_path.open("wb") as logits_file:
        for record in records:
            ids = record["token_ids"]
            encoded = tokenizer.encode(record["text"], add_special_tokens=True)
            if list(map(int, encoded)) != ids:
                hf_tokenizer_mismatch.append(record["id"])
            input_ids = torch.tensor([ids], dtype=torch.long, device="cuda")
            with torch.inference_mode():
                got = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), use_cache=False).logits[0].float().cpu().numpy()
            ref = np.asarray(refs[record["offset"]:record["offset"] + record["length"]])
            if got.shape != ref.shape: raise RuntimeError(f"logit shape mismatch {record['id']}: {got.shape} vs {ref.shape}")
            got.tofile(logits_file)
            lp_ref, lp_got = log_probs(ref), log_probs(got)
            kl = np.sum(np.exp(lp_ref) * (lp_ref - lp_got), axis=-1)
            top1 += int(np.sum(np.argmax(ref, axis=-1) == np.argmax(got, axis=-1)))
            ref_top5 = np.argpartition(ref, -5, axis=-1)[:, -5:]
            got_top5 = np.argpartition(got, -5, axis=-1)[:, -5:]
            top5 += sum(len(set(a.tolist()) & set(b.tolist())) for a, b in zip(ref_top5, got_top5))
            scored += len(ids)
            kl_sum += float(np.sum(kl)); kl_max = max(kl_max, float(np.max(kl)))
            if len(ids) > 1:
                positions = np.arange(len(ids) - 1)
                torch_ce_sum += float(np.sum(-lp_got[positions, ids[1:]]))
                prism_ce_sum += float(np.sum(-lp_ref[positions, ids[1:]]))
                ce_count += len(ids) - 1
            rows.append({"id": record["id"], "tokens": len(ids), "latency_ms_prism": record["latency_ms"],
                         "logits": metrics(ref, got), "mean_kl": float(np.mean(kl)),
                         "top1": float(np.mean(np.argmax(ref, -1) == np.argmax(got, -1)))})
            print(f"parity {record['id']}: {len(ids)} tokens", flush=True)
    torch.cuda.synchronize(); elapsed = time.perf_counter() - started
    torch_refs = np.memmap(torch_logits_path, dtype=np.float32, mode="r", shape=(total_positions, vocab))
    aggregate = metrics(refs[:total_positions], torch_refs)
    report = {
        "status": "teacher_forced_parity_complete", "model_revision": cfg["base_model"]["revision"],
        "adapter": args.adapter, "gpu": torch.cuda.get_device_name(0), "sequences": len(records),
        "torch_checkpoint": args.checkpoint,
        "token_positions": total_positions, "scored_next_token_positions": ce_count,
        "native_tokenizer_mismatches": hf_tokenizer_mismatch,
        "aggregate_logits": aggregate,
        "top1_agreement": top1 / scored, "top5_mean_overlap": top5 / (scored * 5),
        "mean_kl_prism_to_torch": kl_sum / scored, "max_kl": kl_max,
        "cross_entropy_nats_per_token": {"prism": prism_ce_sum / ce_count, "torch": torch_ce_sum / ce_count,
                                           "absolute_delta": abs(prism_ce_sum - torch_ce_sum) / ce_count},
        "torch_forwards_seconds": elapsed, "details": rows,
        "limitations": ["Teacher-forced logits only; no Torch autoregressive generation.",
                        "Native tokenizer mismatch must be empty for acceptance."]
    }
    # Persist compact row-wise metrics; the full reference and Torch logits stay as binary artifacts if requested.
    report["aggregate_distribution_metrics"] = {"top1_agreement": top1 / scored,
                                                 "top5_mean_overlap": top5 / (scored * 5),
                                                 "mean_kl_prism_to_torch": kl_sum / scored, "max_kl": kl_max}
    out.mkdir(parents=True, exist_ok=True)
    (out / ("parity-adapter.json" if args.adapter else "parity-base.json")).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "details"}, indent=2), flush=True)


if __name__ == "__main__": main()
