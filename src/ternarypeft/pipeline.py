# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()


def preflight(config_path: Path) -> dict:
    config = json.loads(config_path.read_text(encoding="utf-8"))
    model_path = Path(os.environ["TERNARYPEFT_BASE_GGUF"])
    hf_config = Path(os.environ["TERNARYPEFT_CONFIG"])
    prism = Path(os.environ["TERNARYPEFT_PRISM_ROOT"])
    if not model_path.is_file(): raise FileNotFoundError(model_path)
    digest = sha256(model_path)
    expected = config["base_model"]["sha256"]
    if digest != expected: raise RuntimeError(f"base model SHA-256 mismatch: {digest} != {expected}")
    if not hf_config.is_file(): raise FileNotFoundError(hf_config)
    if not (prism / "convert_lora_to_gguf.py").is_file(): raise FileNotFoundError(prism / "convert_lora_to_gguf.py")
    prism_revision = subprocess.run(["git", "-C", str(prism), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    expected_prism = config["prism"]["revision"]
    if prism_revision != expected_prism: raise RuntimeError(f"Prism revision mismatch: {prism_revision} != {expected_prism}")
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True, check=True).stdout.strip()
    disk = shutil.disk_usage(model_path.parent)
    report = {"status": "preflight_passed", "model": str(model_path), "model_bytes": model_path.stat().st_size,
              "model_sha256": digest, "expected_revision": config["base_model"]["revision"],
              "prism_revision": prism_revision, "gpu": gpu, "free_disk_bytes": disk.free,
              "torch_version": __import__("torch").__version__,
              "transformers_version": __import__("transformers").__version__}
    print(json.dumps(report, indent=2), flush=True)
    return report


def run_module(module: str, *args: str, env: dict | None = None) -> None:
    run_env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")}
    if env: run_env.update(env)
    command = [sys.executable, "-m", module, *args]
    print("run:", json.dumps(command), flush=True)
    subprocess.run(command, cwd=ROOT, env=run_env, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential train/export/native-eval orchestration")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("preflight", "train", "export", "evaluate", "cycle", "throughput", "gradient-check", "parity-suite"):
        p = sub.add_parser(name); p.add_argument("--config", default=str(ROOT / "configs/bonsai-ptq1.json"))
    sub.choices["train"].add_argument("--dataset", required=True)
    sub.choices["train"].add_argument("--output", required=True)
    sub.choices["train"].add_argument("--steps", type=int, default=50)
    sub.choices["train"].add_argument("--save-every", type=int, default=5)
    sub.choices["train"].add_argument("--resume")
    sub.choices["train"].add_argument("--validation-dataset")
    sub.choices["train"].add_argument("--eval-every", type=int, default=10)
    sub.choices["train"].add_argument("--learning-rate", type=float, default=1e-4)
    sub.choices["train"].add_argument("--max-length", type=int, default=2048)
    sub.choices["train"].add_argument("--seed", type=int, default=13027)
    sub.choices["train"].add_argument("--token-weights-json")
    sub.choices["train"].add_argument("--kl-coefficient", type=float, default=0.0)
    sub.choices["train"].add_argument("--activation-cache-dir")
    sub.choices["train"].add_argument("--offload-prefix", action="store_true")
    sub.choices["train"].add_argument("--skip-prefix-load", action="store_true")
    sub.choices["train"].add_argument("--fused-adamw", action="store_true")
    sub.choices["train"].add_argument("--gradient-checkpointing", action="store_true")
    sub.choices["train"].add_argument("--unpack-groups-per-chunk", type=int, default=8)
    for name in ("export", "evaluate"):
        sub.choices[name].add_argument("--checkpoint", required=True)
        sub.choices[name].add_argument("--output", required=True)
        if name == "evaluate":
            sub.choices[name].add_argument("--emotion-checkpoint")
            sub.choices[name].add_argument("--adapter-type", choices=("speech", "emotion"), default="speech")
            sub.choices[name].add_argument("--prompts", required=True)
    cycle = sub.choices["cycle"]
    cycle.add_argument("--dataset", required=True); cycle.add_argument("--output", required=True)
    cycle.add_argument("--emotion-dataset")
    cycle.add_argument("--prompts", required=True); cycle.add_argument("--steps", type=int, default=50)
    cycle.add_argument("--emotion-steps", type=int, default=50)
    cycle.add_argument("--save-every", type=int, default=5)
    throughput = sub.choices["throughput"]
    throughput.add_argument("--output", required=True); throughput.add_argument("--lengths", default="128,256,512,1024")
    parity = sub.choices["parity-suite"]
    parity.add_argument("--prompts", required=True); parity.add_argument("--output", required=True)
    parity.add_argument("--checkpoint"); parity.add_argument("--adapter")
    parity.add_argument("--min-token-positions", type=int, default=1000)
    args = parser.parse_args()
    config = Path(args.config).resolve()
    if args.command == "preflight": preflight(config); return
    preflight(config)
    if args.command == "gradient-check":
        run_module("ternarypeft.gradient_check")
        return
    if args.command == "parity-suite":
        parity_args = ["ternarypeft.parity_suite", "--config", str(config), "--prompts", args.prompts,
                       "--output", args.output, "--min-token-positions", str(args.min_token_positions)]
        if args.checkpoint: parity_args += ["--checkpoint", args.checkpoint]
        if args.adapter: parity_args += ["--adapter", args.adapter]
        run_module(*parity_args)
        return
    if args.command == "throughput":
        run_module("ternarypeft.throughput", "--config", str(config), "--lengths", args.lengths, "--output", args.output,
                   env={"TERNARYPEFT_OUTPUT": str(Path(args.output).parent)})
        return
    if args.command == "train":
        train_args = ["ternarypeft.train", "--config", str(config), "--dataset", args.dataset, "--output", args.output,
                      "--steps", str(args.steps), "--save-every", str(args.save_every),
                      "--eval-every", str(args.eval_every), "--learning-rate", str(args.learning_rate),
                      "--max-length", str(args.max_length), "--seed", str(args.seed),
                      "--kl-coefficient", str(args.kl_coefficient),
                      "--unpack-groups-per-chunk", str(args.unpack_groups_per_chunk)]
        if args.validation_dataset: train_args += ["--validation-dataset", args.validation_dataset]
        if args.token_weights_json: train_args += ["--token-weights-json", args.token_weights_json]
        if args.activation_cache_dir: train_args += ["--activation-cache-dir", args.activation_cache_dir]
        if args.offload_prefix: train_args.append("--offload-prefix")
        if args.skip_prefix_load: train_args.append("--skip-prefix-load")
        if args.fused_adamw: train_args.append("--fused-adamw")
        if args.gradient_checkpointing: train_args.append("--gradient-checkpointing")
        if args.resume: train_args += ["--resume", args.resume]
        run_module(*train_args, env={"TERNARYPEFT_OUTPUT": args.output})
        return
    if args.command == "export":
        run_module("ternarypeft.export", "--checkpoint", args.checkpoint, "--config", str(config),
                   "--output", args.output, env={"TERNARYPEFT_OUTPUT": str(Path(args.output).parent)})
        return
    if args.command == "evaluate":
        if args.emotion_checkpoint and args.adapter_type == "emotion":
            parser.error("when supplying --emotion-checkpoint, the primary --checkpoint is the SpeechLoRA")
        output = Path(args.output).resolve()
        export_dir = output.parent / "exports"; export_dir.mkdir(parents=True, exist_ok=True)
        primary_gguf = export_dir / (Path(args.checkpoint).name + ".gguf")
        run_module("ternarypeft.export", "--checkpoint", args.checkpoint, "--config", str(config),
                   "--output", str(primary_gguf), env={"TERNARYPEFT_OUTPUT": str(output.parent)})
        native_args = ["ternarypeft.native_eval", "--model", os.environ["TERNARYPEFT_BASE_GGUF"],
                       "--prompts", args.prompts, "--output", args.output]
        if args.adapter_type == "speech": native_args += ["--speech-lora", str(primary_gguf)]
        else: native_args += ["--emotion-lora", str(primary_gguf)]
        if args.emotion_checkpoint:
            emotion_gguf = export_dir / (Path(args.emotion_checkpoint).name + ".gguf")
            run_module("ternarypeft.export", "--checkpoint", args.emotion_checkpoint, "--config", str(config),
                       "--output", str(emotion_gguf), env={"TERNARYPEFT_OUTPUT": str(output.parent)})
            native_args += ["--emotion-lora", str(emotion_gguf)]
        run_module(*native_args)
        return
    root = Path(args.output)
    tasks = [("speech", args.dataset, args.steps)]
    if args.emotion_dataset: tasks.append(("emotion", args.emotion_dataset, args.emotion_steps))
    adapters = {}
    for task_name, dataset, steps in tasks:
        task_out = root / task_name
        run_module("ternarypeft.train", "--config", str(config), "--dataset", dataset, "--output", str(task_out),
                   "--steps", str(steps), "--save-every", str(args.save_every), env={"TERNARYPEFT_OUTPUT": str(task_out)})
        checkpoints = sorted((task_out / "checkpoints").glob("checkpoint-*/adapter_model.safetensors"))
        if not checkpoints: raise RuntimeError(f"training produced no {task_name} checkpoint")
        checkpoint = checkpoints[-1].parent
        lora_file = root / "exports" / f"{task_name}-{checkpoint.name}.gguf"
        lora_file.parent.mkdir(parents=True, exist_ok=True)
        run_module("ternarypeft.export", "--checkpoint", str(checkpoint), "--config", str(config),
                   "--output", str(lora_file), env={"TERNARYPEFT_OUTPUT": str(task_out)})
        adapters[task_name] = lora_file
    native_args = ["ternarypeft.native_eval", "--model", os.environ["TERNARYPEFT_BASE_GGUF"],
                   "--prompts", args.prompts, "--output", str(root / "native-eval.json")]
    if "speech" in adapters: native_args += ["--speech-lora", str(adapters["speech"])]
    if "emotion" in adapters: native_args += ["--emotion-lora", str(adapters["emotion"])]
    run_module(*native_args)


if __name__ == "__main__": main()
