# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from ternarypeft.bonsai_runtime import PackedLinear


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA runtime is unavailable")
def test_packed_linear_cuda_forward_backward_smoke():
    layer = PackedLinear(128, 128).to_empty(device="cuda")
    layer.packed.zero_()
    layer.scales.zero_()
    layer.biases.zero_()
    layer.add_adapter("gpu-smoke", rank=2, alpha=4)
    inputs = torch.randn(1, 3, 128, dtype=torch.bfloat16, device="cuda")
    loss = layer(inputs).float().square().mean()
    loss.backward()
    assert layer.A.weight.grad is not None
    assert layer.B.weight.grad is not None
    assert torch.isfinite(layer.B.weight.grad).all()
