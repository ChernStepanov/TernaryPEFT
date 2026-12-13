# SPDX-License-Identifier: Apache-2.0
"""Compare custom packed-linear autograd with its dense dequantized reference."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .bonsai_runtime import FrozenMatmul, fwht, unpack, unpack_to_dtype


def one_case(rows: int, columns: int, block: int, dtype: torch.dtype) -> dict:
    device = "cuda"
    torch.manual_seed(991 + rows + block)
    packed = torch.randint(0, 2**31 - 1, (rows, columns // 16), device=device, dtype=torch.int64).to(torch.uint32)
    scales = torch.rand((rows, columns // 128), device=device, dtype=torch.float16) * 0.02
    biases = torch.randn((rows, columns // 128), device=device, dtype=torch.float16) * 0.01
    signs = torch.where(torch.rand((columns,), device=device) > 0.5, 1.0, -1.0).to(torch.float16)
    x1 = torch.randn((2, 3, columns), device=device, dtype=dtype, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    upstream = torch.randn((2, 3, rows), device=device, dtype=dtype)
    started = time.perf_counter()
    y1 = FrozenMatmul.apply(x1, packed, scales, biases, signs, block)
    y1.backward(upstream)
    torch.cuda.synchronize(); custom_seconds = time.perf_counter() - started
    dense = unpack(packed, scales, biases).to(dtype)
    direct = unpack_to_dtype(packed, scales, biases, dtype)
    dequant_diff = (direct.float() - dense.float()).abs()
    y2 = F.linear(fwht(x2, signs, block), dense)
    y2.backward(upstream)
    torch.cuda.synchronize()
    out_diff = (y1.float() - y2.float()).abs()
    grad_diff = (x1.grad.float() - x2.grad.float()).abs()
    return {
        "rows": rows, "columns": columns, "block": block, "dtype": str(dtype),
        "forward_max_abs": float(out_diff.max().cpu()),
        "forward_relative_l2": float(torch.linalg.vector_norm(out_diff) / torch.linalg.vector_norm(y2.float()).clamp_min(1e-30)),
        "input_grad_max_abs": float(grad_diff.max().cpu()),
        "input_grad_relative_l2": float(torch.linalg.vector_norm(grad_diff) / torch.linalg.vector_norm(x2.grad.float()).clamp_min(1e-30)),
        "finite": bool(torch.isfinite(y1).all() and torch.isfinite(x1.grad).all()),
        "direct_bf16_max_abs_vs_fp32_reference": float(dequant_diff.max().cpu()),
        "direct_bf16_bitwise_equal": bool(torch.equal(direct, dense)),
        "custom_forward_backward_seconds": custom_seconds,
    }


def main() -> None:
    if not torch.cuda.is_available(): raise RuntimeError("CUDA required")
    cases = [one_case(192, 128, 0, torch.bfloat16), one_case(192, 256, 16, torch.bfloat16),
             one_case(33000, 128, 0, torch.bfloat16)]
    result = {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cases": cases,
              "passed": all(c["finite"] and c["direct_bf16_bitwise_equal"] and
                             c["forward_relative_l2"] < 0.02 and c["input_grad_relative_l2"] < 0.03 for c in cases)}
    output = Path(os.environ.get("TERNARYPEFT_OUTPUT", "/content/ternarypeft-run")) / "gradient-check.json"
    output.parent.mkdir(parents=True, exist_ok=True); output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__": main()
