# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from torch import nn
import torch.nn.functional as F

from ternarypeft.activation_cache import FrozenPrefixActivationCache


class DecoderLayer(nn.Module):
    def __init__(self, tuple_output=True):
        super().__init__()
        self.proj = nn.Linear(8, 8, bias=False)
        self.tuple_output = tuple_output

    def forward(self, hidden_states, **kwargs):
        output = torch.tanh(self.proj(hidden_states))
        return (output,) if self.tuple_output else output


class TinyModel(nn.Module):
    def __init__(self, tuple_output=True):
        super().__init__()
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(16, 8)
        self.model.layers = nn.ModuleList([DecoderLayer(tuple_output) for _ in range(3)])
        self.lm_head = nn.Linear(8, 16, bias=False)
        self.config = SimpleNamespace(layer_types=["full"] * 3)

    def forward(self, input_ids=None, inputs_embeds=None, attention_mask=None, use_cache=False, labels=None):
        hidden = inputs_embeds if inputs_embeds is not None else self.model.embed_tokens(input_ids)
        for layer in self.model.layers:
            output = layer(hidden, attention_mask=attention_mask)
            hidden = output[0] if isinstance(output, (tuple, list)) else output
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, 16), labels[:, 1:].reshape(-1))
        return SimpleNamespace(logits=logits, loss=loss)


@pytest.mark.parametrize("tuple_output", [True, False])
def test_cached_prefix_matches_logits_loss_and_suffix_gradients(tmp_path, tuple_output):
    torch.manual_seed(55)
    model = TinyModel(tuple_output).to(torch.bfloat16)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.model.layers[-1].parameters():
        parameter.requires_grad_(True)
    example = SimpleNamespace(example_id="a", target="target")
    ids = [1, 2, 3, 4, 5]
    labels = [-100, 2, 3, 4, 5]
    cache = FrozenPrefixActivationCache(
        model, tmp_path, prefix_layers=2, base_model_sha256="base",
        tokenizer_fingerprint="tokenizer", template_fingerprint="template",
    )
    stats = cache.build([(example, ids, labels)], device="cpu")
    assert stats["new_records"] == 1
    before = model(input_ids=torch.tensor([ids]), labels=torch.tensor([labels])).logits
    before_loss = F.cross_entropy(before[:, :-1].reshape(-1, 16), torch.tensor([labels])[:, 1:].reshape(-1))
    before_loss.backward()
    expected_grad = model.model.layers[-1].proj.weight.grad.detach().clone()
    model.zero_grad(set_to_none=True)

    reloaded_cache = FrozenPrefixActivationCache(
        model, tmp_path, prefix_layers=2, base_model_sha256="base",
        tokenizer_fingerprint="tokenizer", template_fingerprint="template",
    )
    assert reloaded_cache._prefix_output_is_tuple is tuple_output
    reused = reloaded_cache.build([(example, ids, labels)], device="cpu")
    assert reused["reused_records"] == 1
    hidden = reloaded_cache.get("a", ids, device="cpu")
    reloaded_cache.activate()
    after = model(inputs_embeds=hidden, labels=torch.tensor([labels])).logits
    after_loss = F.cross_entropy(after[:, :-1].reshape(-1, 16), torch.tensor([labels])[:, 1:].reshape(-1))
    after_loss.backward()
    torch.testing.assert_close(after, before, rtol=0, atol=0)
    torch.testing.assert_close(after_loss, before_loss, rtol=0, atol=0)
    torch.testing.assert_close(model.model.layers[-1].proj.weight.grad, expected_grad, rtol=0, atol=0)
    reloaded_cache.disable()


def test_cache_refuses_mismatched_fingerprint_and_token_ids(tmp_path):
    model = TinyModel().to(torch.bfloat16)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.model.layers[-1].parameters():
        parameter.requires_grad_(True)
    example = SimpleNamespace(example_id="a", target="x")
    cache = FrozenPrefixActivationCache(model, tmp_path, prefix_layers=2,
                                        base_model_sha256="base", tokenizer_fingerprint="tok",
                                        template_fingerprint="tpl")
    cache.build([(example, [1, 2], [-100, 2])], device="cpu")
    with pytest.raises(FileNotFoundError):
        cache.get("a", [2, 1], device="cpu")
    changed = FrozenPrefixActivationCache(model, tmp_path, prefix_layers=2,
                                          base_model_sha256="changed", tokenizer_fingerprint="tok",
                                          template_fingerprint="tpl")
    assert changed.fingerprint != cache.fingerprint
    with pytest.raises(FileNotFoundError):
        changed.get("a", [1, 2], device="cpu")


def test_cache_checksum_detects_corruption_and_rebuilds(tmp_path):
    model = TinyModel().to(torch.bfloat16)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.model.layers[-1].parameters():
        parameter.requires_grad_(True)
    example = SimpleNamespace(example_id="a", target="x")
    rows = [(example, [1, 2, 3], [-100, 2, 3])]
    cache = FrozenPrefixActivationCache(model, tmp_path, prefix_layers=2,
                                        base_model_sha256="base", tokenizer_fingerprint="tok",
                                        template_fingerprint="tpl")
    cache.build(rows, device="cpu")
    path = cache._record_path("a", [1, 2, 3])
    path.write_bytes(path.read_bytes() + b"corrupt")
    with pytest.raises(FileNotFoundError):
        cache.get("a", [1, 2, 3], device="cpu")
    before_new_records = cache.new_records
    rebuilt = cache.build(rows, device="cpu")
    assert rebuilt["new_records"] - before_new_records == 1
    assert rebuilt["activation_cache_bytes"] == path.stat().st_size
    assert cache.verify(rows)["verified_rows"] == 1


def test_cache_remove_only_deletes_one_fingerprint_root(tmp_path):
    model = TinyModel().to(torch.bfloat16)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.model.layers[-1].parameters():
        parameter.requires_grad_(True)
    cache = FrozenPrefixActivationCache(model, tmp_path, prefix_layers=2,
                                        base_model_sha256="base", tokenizer_fingerprint="tok",
                                        template_fingerprint="tpl")
    sibling = tmp_path / "keep-me.txt"
    sibling.write_text("safe")
    result = cache.remove()
    assert result["removed"] == str(cache.root.resolve())
    assert sibling.read_text() == "safe"


def test_cache_refuses_nonzero_dropout_in_frozen_prefix(tmp_path):
    model = TinyModel().to(torch.bfloat16)
    model.model.layers[0].dropout = nn.Dropout(p=0.1)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.model.layers[-1].parameters():
        parameter.requires_grad_(True)
    with pytest.raises(ValueError, match="dropout"):
        FrozenPrefixActivationCache(model, tmp_path, prefix_layers=2,
                                    base_model_sha256="base", tokenizer_fingerprint="tok",
                                    template_fingerprint="tpl")
