# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from urllib.request import Request, urlopen


def get_json(url: str, timeout: float = 3.0):
    with urlopen(url, timeout=timeout) as response: return json.load(response)


def post_json(url: str, body: dict, timeout: float = 600.0):
    request = Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response: return json.load(response)


def gpu_snapshot() -> str | None:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception: return None


def start_server(cmd: list[str], log_path: Path, base_url: str):
    with log_path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    deadline = time.monotonic() + 900
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"Prism server exited with code {process.returncode}; see {log_path}")
        try:
            get_json(base_url + "/health", 2.0)
            return process
        except Exception: time.sleep(2)
    process.terminate()
    raise TimeoutError("Prism server did not become ready")


def stop_server(process):
    process.terminate()
    try: process.wait(timeout=30)
    except subprocess.TimeoutExpired: process.kill(); process.wait()


def used_vram_mib(snapshot: str | None) -> int | None:
    if not snapshot: return None
    try: return int(snapshot.split(",")[1].strip())
    except Exception: return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Run native PrismML evaluation; no Torch generation")
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--prism-server", default=os.environ.get("TERNARYPEFT_PRISM_SERVER"), type=Path)
    parser.add_argument("--speech-lora", type=Path)
    parser.add_argument("--emotion-lora", type=Path)
    parser.add_argument("--grammar-file", type=Path,
                        help="Optional GBNF file sent as the pinned PrismML chat-completions grammar field")
    parser.add_argument("--prompts", required=True, type=Path, help="JSONL with id and messages fields")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--resume-events", type=Path,
                        help="Previously downloaded full-result JSONL; completed variant/prompt pairs are skipped")
    parser.add_argument("--port", type=int, default=4190)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--ctx-size", type=int, default=4096)
    parser.add_argument("--batch-size", type=int, default=512,
                        help="PrismML logical batch size; lower this if model loading runs out of VRAM")
    parser.add_argument("--ubatch-size", type=int, default=128,
                        help="PrismML physical batch size; lower this if model loading runs out of VRAM")
    parser.add_argument("--flash-attn", choices=("on", "off", "auto"), default="off")
    parser.add_argument("--reasoning", choices=("off", "on", "auto"), default="off")
    parser.add_argument("--reasoning-effort", default="default")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--speech-scale", type=float, default=1.0)
    parser.add_argument("--emotion-scale", type=float, default=1.0)
    args = parser.parse_args()
    if args.prism_server is None: parser.error("--prism-server or TERNARYPEFT_PRISM_SERVER is required")
    adapters = [x for x in (args.speech_lora, args.emotion_lora) if x]
    base_cmd = [str(args.prism_server), "--model", str(args.model), "--n-gpu-layers", "99",
                "--ctx-size", str(args.ctx_size), "--batch-size", str(args.batch_size),
                "--ubatch-size", str(args.ubatch_size), "--flash-attn", args.flash_attn,
                "--jinja", "--reasoning", args.reasoning, "--reasoning-format", "deepseek",
                "--reasoning-effort", args.reasoning_effort,
                # LoRA scales change between evaluation variants. Reusing cached
                # prompt KV from a different scale contaminates the next run.
                "--no-cache-prompt",
                "--host", "127.0.0.1", "--port", str(args.port),
                "--alias", "ternarypeft-bonsai"]
    if args.reasoning == "off":
        base_cmd.append("--no-reasoning-preserve")
    cmd = [*base_cmd]
    if adapters:
        cmd.append("--lora-init-without-apply")
        for path in adapters: cmd.extend(["--lora", str(path)])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    grammar = args.grammar_file.read_text(encoding="utf-8") if args.grammar_file else None
    server_log = args.output.with_suffix(".server.log")
    base = f"http://127.0.0.1:{args.port}"
    gpu_before = gpu_snapshot()
    base_loaded = None
    prompts = [json.loads(line) for line in args.prompts.read_text(encoding="utf-8").splitlines() if line.strip()]
    results = (
        [json.loads(line) for line in args.resume_events.read_text(encoding="utf-8").splitlines() if line.strip()]
        if args.resume_events else []
    )
    completed = {(row.get("variant"), row.get("id")) for row in results}
    progress_path = args.output.with_suffix(".events.jsonl")
    progress_path.write_text("", encoding="utf-8")

    def save_progress(result: dict) -> None:
        with progress_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            stream.flush()

    if adapters:
        missing_base = [prompt for prompt in prompts if ("base", prompt.get("id")) not in completed]
        base_process = None
        if missing_base:
            base_process = start_server(base_cmd, server_log.with_suffix(".base.log"), base)
            base_loaded = gpu_snapshot()
        for prompt in missing_base:
            body = {"model": "ternarypeft-bonsai", "messages": prompt["messages"],
                    "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed,
                    "max_tokens": args.max_tokens, "stream": False}
            if grammar is not None:
                body["grammar"] = grammar
            started = time.perf_counter()
            response = post_json(base + "/v1/chat/completions", body)
            elapsed = time.perf_counter() - started
            choice = response["choices"][0]
            message = choice.get("message", {})
            usage = response.get("usage", {})
            completion_tokens = int(usage.get("completion_tokens", 0))
            result = {"id": prompt.get("id"), "variant": "base",
                      "reasoning_text": message.get("reasoning_content", ""),
                      "text": message.get("content", ""),
                      "finish_reason": choice.get("finish_reason"), "usage": usage,
                      "elapsed_seconds": elapsed,
                      "tokens_per_second": completion_tokens / elapsed if completion_tokens and elapsed else None,
                      "lora": []}
            results.append(result)
            completed.add(("base", result["id"]))
            save_progress(result)
            print(json.dumps({key: value for key, value in result.items() if key not in ("text", "reasoning_text")},
                             ensure_ascii=False), flush=True)
        if base_process is not None:
            stop_server(base_process)
    process = start_server(cmd, server_log, base)
    try:
        adapters_loaded = gpu_snapshot()
        loaded = get_json(base + "/lora-adapters") if adapters else []
        by_name = {Path(row["path"]).name: int(row["id"]) for row in loaded}
        scales = {}
        if args.speech_lora:
            name = args.speech_lora.name
            if name not in by_name: raise RuntimeError(f"Prism did not report the SpeechLoRA adapter: {name}")
            scales["speech"] = by_name[name]
        if args.emotion_lora:
            name = args.emotion_lora.name
            if name not in by_name: raise RuntimeError(f"Prism did not report the EmotionLoRA adapter: {name}")
            scales["emotion"] = by_name[name]
        variants = []
        if args.speech_lora: variants.append("speech")
        if args.emotion_lora: variants.append("emotion")
        if args.speech_lora and args.emotion_lora: variants.append("combined")
        if adapters: variants.append("base_after_adapters")
        else: variants = ["base"]
        for variant in variants:
            if variant == "base_after_adapters":
                requested = [{"id": adapter_id, "scale": 0.0} for adapter_id in scales.values()]
            elif variant == "speech": requested = [{"id": adapter_id, "scale": args.speech_scale if name == "speech" else 0.0} for name, adapter_id in scales.items()]
            elif variant == "emotion": requested = [{"id": adapter_id, "scale": args.emotion_scale if name == "emotion" else 0.0} for name, adapter_id in scales.items()]
            else: requested = [{"id": adapter_id, "scale": args.speech_scale if name == "speech" else args.emotion_scale} for name, adapter_id in scales.items()]
            for prompt in prompts:
                if (variant, prompt.get("id")) in completed:
                    continue
                body = {"model": "ternarypeft-bonsai", "messages": prompt["messages"],
                        "temperature": args.temperature, "top_p": args.top_p, "seed": args.seed,
                        "max_tokens": args.max_tokens, "stream": False, "lora": requested}
                if grammar is not None:
                    body["grammar"] = grammar
                started = time.perf_counter()
                response = post_json(base + "/v1/chat/completions", body)
                elapsed = time.perf_counter() - started
                choice = response["choices"][0]
                message = choice.get("message", {})
                usage = response.get("usage", {})
                completion_tokens = int(usage.get("completion_tokens", 0))
                result = {"id": prompt.get("id"), "variant": variant,
                          "reasoning_text": message.get("reasoning_content", ""),
                          "text": message.get("content", ""),
                          "finish_reason": choice.get("finish_reason"), "usage": usage,
                          "elapsed_seconds": elapsed,
                          "tokens_per_second": completion_tokens / elapsed if completion_tokens and elapsed else None,
                          "lora": requested}
                results.append(result)
                completed.add((variant, result["id"]))
                save_progress(result)
                print(json.dumps({key: value for key, value in result.items() if key not in ("text", "reasoning_text")},
                                 ensure_ascii=False), flush=True)
        baseline = {row["id"]: row["text"] for row in results if row["variant"] == "base"}
        baseline_reasoning = {row["id"]: row.get("reasoning_text", "") for row in results if row["variant"] == "base"}
        returns_to_base = all(
            baseline.get(row["id"]) == row["text"]
            and baseline_reasoning.get(row["id"]) == row.get("reasoning_text", "")
            for row in results if row["variant"] == "base_after_adapters"
        )
        report = {"status": "native_prism_evaluation_complete", "model": str(args.model),
                  "adapters": {name: str(path) for name, path in (("speech", args.speech_lora), ("emotion", args.emotion_lora)) if path},
                  "adapter_ids": scales, "adapter_scales": {"speech": args.speech_scale, "emotion": args.emotion_scale},
                  "variants": (["base"] + variants) if adapters else variants,
                  "base_reproduced_after_adapter_requests": returns_to_base,
                  "gpu_before": gpu_before, "gpu_base_loaded": base_loaded, "gpu_adapters_loaded": adapters_loaded,
                  "gpu_after": gpu_snapshot(), "results": results,
                  "max_tokens": args.max_tokens, "prompt_cache_enabled": False,
                  "sampling": {"temperature": args.temperature, "top_p": args.top_p, "seed": args.seed},
                  "reasoning": {"mode": args.reasoning, "effort": args.reasoning_effort,
                                "format": "deepseek", "separate_from_final": True},
                  "grammar_file": str(args.grammar_file) if args.grammar_file else None,
                  "grammar_sha256": hashlib.sha256(grammar.encode("utf-8")).hexdigest() if grammar is not None else None,
                  "chat_template": "PrismML model tokenizer template with --jinja",
                  "note": "All generations were produced by native PrismML, never by Torch."}
        if adapters:
            base_vram = used_vram_mib(base_loaded)
            adapters_vram = used_vram_mib(adapters_loaded)
            if base_vram is not None and adapters_vram is not None:
                report["adapter_extra_vram_mib"] = adapters_vram - base_vram
        base_by_id = {row["id"]: row["text"] for row in results if row["variant"] == "base"}
        report["behavior_changed_vs_base"] = {
            variant: sum(row["id"] in base_by_id and row["text"] != base_by_id[row["id"]] for row in results if row["variant"] == variant)
            for variant in variants if variant not in ("base", "base_after_adapters")
        }
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({k: v for k, v in report.items() if k != "results"}, ensure_ascii=False, indent=2), flush=True)
    finally:
        stop_server(process)


if __name__ == "__main__": main()
