# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from ternarypeft.bonsai_runtime import PackedLinear
from ternarypeft.model import TernaryModel


def fake_core():
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = nn.Module()
            self.mlp.gate_proj = PackedLinear(128, 128).to_empty(device="cpu")
            self.mlp.up_proj = PackedLinear(128, 128).to_empty(device="cpu")
            self.mlp.down_proj = PackedLinear(128, 128).to_empty(device="cpu")

    class Core(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(layer_types=["full"] * 5)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([Block() for _ in range(5)])

        def forward(self, *args, **kwargs):
            return (args, kwargs)

    return Core()


def wrapper(base_model_sha256=None):
    return TernaryModel(fake_core(), tokenizer=object(), model_path=Path("base.gguf"),
                        config_path=Path("config.json"), cache_path=Path("cache.safetensors"), device="cuda",
                        base_model_sha256=base_model_sha256)


def test_add_adapter_selects_last_layers_and_targets():
    model = wrapper()
    result = model.add_adapter(name="speech", rank=2, alpha=4, layers="last:2", targets=("gate_proj",))
    assert result["modules"] == ["model.layers.3.mlp.gate_proj", "model.layers.4.mlp.gate_proj"]
    assert result["trainable_parameters"] == 1024
    assert 0 < result["trainable_fraction"] < 0.01
    assert all(p.requires_grad for p in model.trainable_parameters())


def test_explicit_layers_and_regex():
    model = wrapper()
    result = model.add_adapter(name="custom", rank=1, alpha=1, layers=[2], targets=(),
                               target_regex=r"\.down_proj$")
    assert result["modules"] == ["model.layers.2.mlp.down_proj"]


def test_only_one_adapter_is_supported():
    model = wrapper()
    model.add_adapter(layers=[4], targets=("gate_proj",))
    with pytest.raises(RuntimeError, match="one active adapter"):
        model.add_adapter(name="second", layers=[3], targets=("gate_proj",))


def test_rejects_unimplemented_dropout_and_bad_layer_selector():
    model = wrapper()
    with pytest.raises(ValueError, match="dropout"):
        model.add_adapter(dropout=0.1)
    with pytest.raises(ValueError, match="last:N"):
        model.add_adapter(layers="all", targets=("gate_proj",))


def test_adapter_forward_has_trainable_gradients(tmp_path):
    model = wrapper()
    model.add_adapter(name="grad", rank=2, alpha=4, layers=[4], targets=("gate_proj",))
    layer = model.core.model.layers[4].mlp.gate_proj
    layer.packed.zero_(); layer.scales.zero_(); layer.biases.zero_()
    x = torch.randn(2, 3, 128, dtype=torch.bfloat16)
    output = layer(x)
    output.float().square().mean().backward()
    assert layer.B.weight.grad is not None
    assert torch.isfinite(layer.B.weight.grad).all()
    saved = model.save_adapter(tmp_path / "adapter")
    assert saved.is_file()
    assert (tmp_path / "adapter" / "adapter_config.json").is_file()



def test_adapter_round_trip_load_and_selection_mismatch(tmp_path):
    source = wrapper("base-hash-a")
    source.add_adapter(name="roundtrip", rank=2, alpha=4, layers="last:2", targets=("gate_proj",))
    source_weights = [p.detach().clone() for p in source.trainable_parameters()]
    source.save_adapter(tmp_path / "adapter")

    target = wrapper("base-hash-a")
    target.add_adapter(name="roundtrip", rank=2, alpha=4, layers="last:2", targets=("gate_proj",))
    assert target.load_adapter(tmp_path / "adapter") == len(source_weights)
    for expected, actual in zip(source_weights, target.trainable_parameters()):
        torch.testing.assert_close(expected, actual, rtol=0, atol=0)

    mismatched = wrapper()
    mismatched.add_adapter(name="wrong", rank=1, alpha=1, layers="last:2", targets=("gate_proj",))
    with pytest.raises(ValueError, match="adapter r mismatch"):
        mismatched.load_adapter(tmp_path / "adapter")

    wrong_base = wrapper("base-hash-b")
    wrong_base.add_adapter(name="roundtrip", rank=2, alpha=4, layers="last:2", targets=("gate_proj",))
    with pytest.raises(ValueError, match="SHA-256"):
        wrong_base.load_adapter(tmp_path / "adapter")
