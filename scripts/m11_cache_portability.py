# SPDX-License-Identifier: Apache-2.0
#!/usr/bin/env python3
"""Read and checksum activation-cache records in a fresh process without model weights."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn

from ternarypeft.activation_cache import FrozenPrefixActivationCache


class CacheBoundary(nn.Module):
    def __init__(self, layer_types):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([nn.Identity() for _ in layer_types])
        self.config = SimpleNamespace(layer_types=layer_types)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True, type=Path)
    ap.add_argument("--rows", required=True, type=Path,
                    help="JSON array of objects with example_id and token_ids")
    args = ap.parse_args()
    cache_roots = [p for p in args.cache_dir.iterdir() if p.is_dir() and (p / "cache-manifest.json").is_file()]
    if len(cache_roots) != 1:
        raise RuntimeError(f"expected one cache fingerprint under {args.cache_dir}, found {len(cache_roots)}")
    manifest = json.loads((cache_roots[0] / "cache-manifest.json").read_text())
    sig = manifest["signature"]
    cache = FrozenPrefixActivationCache(
        CacheBoundary(sig["layer_types"]), args.cache_dir,
        prefix_layers=sig["prefix_layers"], base_model_sha256=sig["base_model_sha256"],
        tokenizer_fingerprint=sig["tokenizer_fingerprint"],
        template_fingerprint=sig["template_fingerprint"], dtype=torch.bfloat16)
    rows = json.loads(args.rows.read_text())
    tuples = [(SimpleNamespace(example_id=x["example_id"]), x["token_ids"], []) for x in rows]
    verified = cache.verify(tuples)
    output = []
    for row in rows:
        tensor = cache.get(row["example_id"], row["token_ids"], device="cpu")
        output.append({"example_id": row["example_id"], "shape": list(tensor.shape),
                       "dtype": str(tensor.dtype), "device": str(tensor.device),
                       "finite": bool(torch.isfinite(tensor).all())})
    print(json.dumps({"status": "fresh_process_cache_read_ok", "verified": verified,
                      "rows": output}, indent=2))


if __name__ == "__main__":
    main()
