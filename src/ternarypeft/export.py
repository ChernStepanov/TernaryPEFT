# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path


def export_checkpoint(checkpoint: Path, config_path: Path, prism_root: Path, output: Path, dry_run: bool = False) -> Path:
    pack = json.loads(config_path.read_text(encoding="utf-8"))
    hf = dict(pack.get("text_config", pack))
    hf.update({"model_type": "qwen3_5_text", "architectures": ["Qwen3_5ForCausalLM"], "tie_word_embeddings": False})
    # Prism's pinned Qwen LoRA converter currently asserts that Qwen has at
    # least one MTP layer unless it reads a model config advertising zero.
    # Bonsai has no MTP tensors; this metadata-only sentinel lets the
    # converter build the normal transformer tensor map while exporting only
    # our base-layer LoRA tensors. It does not alter the GGUF base model.
    hf["mtp_num_hidden_layers"] = 1
    meta = output.parent / "hf-base-metadata"
    meta.mkdir(parents=True, exist_ok=True)
    (meta / "config.json").write_text(json.dumps(hf, indent=2) + "\n", encoding="utf-8")
    args = ["--base", str(meta), "--outfile", str(output), "--outtype", "f16", str(checkpoint)]
    cmd = ["python", str(prism_root / "convert_lora_to_gguf.py"), *args]
    print("command:", json.dumps(cmd), flush=True)
    if dry_run:
        return output
    subprocess.run(cmd, check=True, cwd=prism_root, env={**os.environ, "PYTHONPATH": str(prism_root / "gguf-py")})
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("LoRA converter returned without a non-empty GGUF adapter")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--prism-root", default=os.environ.get("TERNARYPEFT_PRISM_ROOT"), type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.prism_root is None: parser.error("--prism-root or TERNARYPEFT_PRISM_ROOT is required")
    result = export_checkpoint(args.checkpoint, args.config, args.prism_root, args.output, args.dry_run)
    print(json.dumps({"output": str(result), "exists": result.exists(), "bytes": result.stat().st_size if result.exists() else None}, indent=2))


if __name__ == "__main__": main()
