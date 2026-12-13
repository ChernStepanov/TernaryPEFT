# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from ternarypeft.losses import (LOSS_GROUPS, causal_token_cross_entropy,
                                group_cross_entropy, masked_kl_divergence,
                                target_token_group_shares, tokenizer_target_groups,
                                weighted_token_vector)


class FastTokenizer:
    is_fast = True
    eos_token_id = 99

    def __call__(self, text, *, add_special_tokens, return_offsets_mapping):
        return {"input_ids": list(range(len(text))),
                "offset_mapping": [(i, i + 1) for i in range(len(text))]}


def test_equal_weights_match_ordinary_causal_cross_entropy():
    torch.manual_seed(7)
    logits = torch.randn(2, 6, 11, requires_grad=True)
    labels = torch.tensor([[-100, -100, 2, 3, 4, 5], [-100, 1, 2, 3, 4, -100]])
    ordinary = causal_token_cross_entropy(logits, labels)
    weighted = causal_token_cross_entropy(logits, labels, torch.ones_like(labels, dtype=torch.float32))
    torch.testing.assert_close(ordinary, weighted, rtol=0, atol=3e-7)
    weighted.backward()
    assert torch.isfinite(logits.grad).all()


def test_tag_spans_partition_tokens_and_vector_weights():
    target = 'A <emotion type="happy">Hi!</emotion> B'
    offsets = [(i, i + 1) for i in range(len(target))] + [(0, 0)]
    shares = target_token_group_shares(target, offsets, terminal_count=0)
    assert set().union(*(set(row) for row in shares)) == set(LOSS_GROUPS) - {"terminal"}
    weights = weighted_token_vector(shares,
                                    {**{group: 1.0 for group in LOSS_GROUPS}, "emotion_label": 3.0},
                                    device="cpu", dtype=torch.float32)
    assert weights.numel() == len(offsets)
    assert weights[-1].item() == 1.0
    label_start = target.index("happy")
    assert weights.new_tensor(shares[label_start]["emotion_label"]).item() == 1.0


def test_tokenizer_offsets_require_exact_target_alignment():
    tokenizer = FastTokenizer()
    target = "<emotion type=\"sad\">No.</emotion>"
    body_ids = list(range(len(target)))
    groups = tokenizer_target_groups(tokenizer, target, body_ids + [99])
    assert len(groups) == len(body_ids) + 1
    assert groups[-1] == {"terminal": 1.0}
    with pytest.raises(ValueError, match="does not match"):
        tokenizer_target_groups(tokenizer, target, body_ids[::-1] + [99])


def test_group_loss_and_masked_kl_are_finite():
    logits = torch.randn(1, 5, 7, requires_grad=True)
    labels = torch.tensor([[-100, 1, 2, 3, 4]])
    shares = [{"text": 1.0}, {"emotion_label": 1.0}, {"close_tag": 1.0}, {"terminal": 1.0}]
    groups = group_cross_entropy(logits, labels, shares)
    assert groups["open_tag"] == (None, 0.0)
    assert all(value is not None and mass == 1
               for group, (value, mass) in groups.items() if group != "open_tag")
    zero = masked_kl_divergence(logits, logits.detach(), labels)
    torch.testing.assert_close(zero, torch.zeros_like(zero), atol=1e-6, rtol=0)
    (groups["text"][0] + zero).backward()
    assert torch.isfinite(logits.grad).all()


def test_invalid_token_weights_rejected():
    logits = torch.randn(1, 3, 5)
    labels = torch.tensor([[-100, 2, 3]])
    with pytest.raises(ValueError, match="finite"):
        causal_token_cross_entropy(logits, labels, torch.tensor([[1.0, float("nan"), 1.0]]))
    with pytest.raises(ValueError, match="unknown"):
        weighted_token_vector([{"text": 1.0}], {"wat": 1.0}, device="cpu", dtype=torch.float32)
