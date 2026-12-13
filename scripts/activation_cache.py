# SPDX-License-Identifier: Apache-2.0
#!/usr/bin/env python3
"""Build, inspect, and safely remove frozen-prefix activation caches."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_cache_roots(cache_dir: Path) -> list[dict]:
    rows = []
    if not cache_dir.exists():
        return rows
    for root in sorted(p for p in cache_dir.iterdir() if p.is_dir()):
        manifest_path = root / "cache-manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        files = [p for p in root.glob("*.safetensors") if p.is_file()]
        rows.append({"path": str(root), "fingerprint": manifest.get("fingerprint"),
                     "records": len(files), "bytes": sum(p.stat().st_size for p in files),
                     "manifest_bytes": manifest_path.stat().st_size,
                     "signature": manifest.get("signature"),
                     "checksummed_records": len(manifest.get("records", {}))})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build", help="Build or reuse rows from a JSONL corpus")
    build.add_argument("--data", action="append", required=True, help="JSONL input; repeat for train/validation")
    build.add_argument("--cache-dir", required=True)
    build.add_argument("--max-length", type=int, default=512)
    build.add_argument("--config", default=str(ROOT / "configs/bonsai-ptq1.json"))
    info = sub.add_parser("info", help="Inspect cache sizes and fingerprints")
    info.add_argument("--cache-dir", required=True)
    clean = sub.add_parser("clean", help="Remove one exact fingerprinted cache directory")
    clean.add_argument("--cache-dir", required=True)
    clean.add_argument("--fingerprint", required=True)
    clean.add_argument("--confirm-fingerprint", required=True,
                       help="Must exactly repeat --fingerprint to prevent accidental cleanup")
    args = parser.parse_args()
    cache_dir = Path(args.cache_dir).expanduser().resolve()

    if args.command == "info":
        print(json.dumps({"cache_dir": str(cache_dir), "caches": list_cache_roots(cache_dir)}, indent=2))
        return
    if args.command == "clean":
        if args.fingerprint != args.confirm_fingerprint:
            parser.error("--confirm-fingerprint must exactly match --fingerprint")
        target = (cache_dir / args.fingerprint).resolve()
        if target.parent != cache_dir or not (target / "cache-manifest.json").is_file():
            parser.error("refusing cleanup: target must be one manifested fingerprint under --cache-dir")
        size = sum(p.stat().st_size for p in target.rglob("*") if p.is_file())
        shutil.rmtree(target)
        print(json.dumps({"removed": str(target), "bytes_removed": size}, indent=2))
        return

    from ternarypeft.activation_cache import FrozenPrefixActivationCache
    from ternarypeft.bonsai_runtime import load_model
    from ternarypeft.data import encode_target_only, load_jsonl
    config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    lora = config["lora"]
    model, tokenizer, _trainable, _fields = load_model(
        os.environ["TERNARYPEFT_CONFIG"], rank=int(lora["rank"]), alpha=int(lora["alpha"]),
        target_last_blocks=int(lora["target_last_blocks"]),
        target_modules=tuple(lora["target_modules"]),
        tokenizer_path=os.environ.get("TERNARYPEFT_TOKENIZER_PATH"),
    )
    rows = []
    for input_path in args.data:
        path = Path(input_path)
        rows.extend((example, *encode_target_only(tokenizer, example, args.max_length))
                    for example in load_jsonl(path))
    tokenizer_blob = json.dumps({"vocab": tokenizer.get_vocab(),
                                 "special_tokens": tokenizer.special_tokens_map,
                                 "template": getattr(tokenizer, "chat_template", None)},
                                sort_keys=True, ensure_ascii=False, default=str,
                                separators=(",", ":")).encode("utf-8")
    base_path = Path(os.environ["TERNARYPEFT_BASE_GGUF"])
    cache = FrozenPrefixActivationCache(
        model, cache_dir,
        prefix_layers=len(model.model.layers) - int(lora["target_last_blocks"]),
        base_model_sha256=sha256(base_path),
        tokenizer_fingerprint=hashlib.sha256(tokenizer_blob).hexdigest(),
        template_fingerprint=hashlib.sha256(str(getattr(tokenizer, "chat_template", "")).encode()).hexdigest(),
        dtype=torch.bfloat16,
    )
    start = time.perf_counter()
    result = cache.build(rows, device="cuda")
    elapsed = time.perf_counter() - start
    result.update({"cache_build_wall_seconds": elapsed,
                   "input_jsonl": [{"path": str(Path(p).resolve()), "sha256": sha256(Path(p))}
                                   for p in args.data],
                   "max_length": args.max_length,
                   "cache_dir": str(cache_dir)})
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
