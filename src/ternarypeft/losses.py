# SPDX-License-Identifier: Apache-2.0
"""Composable causal-LM loss helpers for teacher-forced training."""
from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence

import torch
import torch.nn.functional as F


LOSS_GROUPS = ("text", "open_tag", "emotion_label", "close_tag", "terminal")
_TAG_RE = re.compile(r"<emotion\s+type=['\"]([a-z_]+)['\"]\s*>", re.IGNORECASE)
_CLOSE = "</emotion>"


def causal_token_cross_entropy(logits: torch.Tensor, labels: torch.Tensor,
                               token_weights: torch.Tensor | None = None) -> torch.Tensor:
    """Token-weighted teacher-forced CE with Hugging Face's causal shift.

    ``token_weights`` is aligned with labels (B,L). Ignored labels always have
    zero weight. An all-ones vector is numerically equivalent to ordinary
    shifted cross entropy, up to standard floating-point reduction error.
    """
    if logits.ndim != 3 or labels.ndim != 2 or logits.shape[:2] != labels.shape:
        raise ValueError("logits must be [batch, sequence, vocab] and labels [batch, sequence]")
    shifted_logits = logits[:, :-1, :].float().contiguous().view(-1, logits.shape[-1])
    shifted_labels = labels[:, 1:].contiguous().view(-1)
    valid = shifted_labels != -100
    if not bool(valid.any()):
        raise ValueError("labels contain no supervised causal target tokens")
    per_token = F.cross_entropy(shifted_logits, shifted_labels, reduction="none", ignore_index=-100)
    if token_weights is None:
        return per_token[valid].mean()
    if token_weights.shape != labels.shape:
        raise ValueError("token_weights must have the same [batch, sequence] shape as labels")
    weights = token_weights[:, 1:].reshape(-1).to(device=per_token.device, dtype=per_token.dtype)
    if not bool(torch.isfinite(weights).all()) or bool((weights < 0).any()):
        raise ValueError("token weights must be finite and non-negative")
    weights = weights * valid.to(weights.dtype)
    denom = weights.sum()
    if float(denom.detach()) <= 0:
        raise ValueError("supervised token weights sum to zero")
    return (per_token * weights).sum() / denom


def target_token_group_shares(target: str, offsets: Sequence[Sequence[int]],
                              terminal_count: int = 1) -> list[dict[str, float]]:
    """Map target-token character offsets to text/tag/label/EOT fractions.

    Tokens crossing a boundary are fractionally assigned by the number of
    covered characters. This avoids brittle substring token-ID searches.
    ``terminal_count`` appends that many end-of-turn tokens after target text.
    """
    char_groups = ["text"] * len(target)
    for match in _TAG_RE.finditer(target):
        label_start, label_end = match.span(1)
        for i in range(match.start(), label_start):
            char_groups[i] = "open_tag"
        for i in range(label_start, label_end):
            char_groups[i] = "emotion_label"
        for i in range(label_end, match.end()):
            char_groups[i] = "open_tag"
    start = 0
    while True:
        start = target.find(_CLOSE, start)
        if start < 0:
            break
        for i in range(start, start + len(_CLOSE)):
            char_groups[i] = "close_tag"
        start += len(_CLOSE)

    result: list[dict[str, float]] = []
    for pair in offsets:
        if len(pair) != 2:
            raise ValueError("token offsets must be pairs of character positions")
        lo, hi = int(pair[0]), int(pair[1])
        if lo < 0 or hi < lo or hi > len(target):
            raise ValueError(f"token offset {(lo, hi)} is outside target text")
        if hi == lo:
            result.append({"text": 1.0})
            continue
        counts: dict[str, int] = {}
        for group in char_groups[lo:hi]:
            counts[group] = counts.get(group, 0) + 1
        span = hi - lo
        result.append({key: value / span for key, value in counts.items()})
    result.extend({"terminal": 1.0} for _ in range(terminal_count))
    return result


def tokenizer_target_groups(tokenizer, target: str, observed_target_ids: Sequence[int]) -> list[dict[str, float]]:
    """Build target category shares and verify tokenizer/offset alignment."""
    if not getattr(tokenizer, "is_fast", False):
        raise ValueError("token-weighted groups require a fast tokenizer with character offsets")
    encoded = tokenizer(target, add_special_tokens=False, return_offsets_mapping=True)
    ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]
    if ids and isinstance(ids[0], list):
        ids, offsets = ids[0], offsets[0]
    ids = [int(x) for x in ids]
    observed = [int(x) for x in observed_target_ids]
    if observed[:len(ids)] != ids:
        raise ValueError("standalone target tokenization does not match the chat-template target prefix")
    tail = observed[len(ids):]
    terminal_id = getattr(tokenizer, "eos_token_id", None)
    if terminal_id is None or any(x != int(terminal_id) for x in tail):
        raise ValueError("chat-template target suffix is not only the tokenizer EOS/end-of-turn token")
    return target_token_group_shares(target, offsets, terminal_count=len(tail))


def weighted_token_vector(shares: Sequence[Mapping[str, float]], weights: Mapping[str, float],
                           *, device: torch.device | str, dtype: torch.dtype) -> torch.Tensor:
    """Convert category fractions into one scalar weight per target token."""
    if not isinstance(weights, Mapping):
        raise TypeError("loss group weights must be a mapping")
    unknown = set(weights) - set(LOSS_GROUPS)
    if unknown:
        raise ValueError(f"unknown token loss groups: {sorted(unknown)}")
    normalized = {group: float(weights.get(group, 1.0)) for group in LOSS_GROUPS}
    if any(not math.isfinite(value) or value < 0 for value in normalized.values()):
        raise ValueError("loss group weights must be finite and non-negative")
    values = [sum(float(frac) * normalized[group] for group, frac in share.items()) for share in shares]
    return torch.tensor(values, device=device, dtype=dtype)


def group_cross_entropy(logits: torch.Tensor, labels: torch.Tensor,
                        shares: Sequence[Mapping[str, float]]) -> dict[str, tuple[torch.Tensor | None, float]]:
    """Compute CE mean and effective token mass per group for one unpadded row."""
    if logits.shape[0] != 1 or labels.shape[0] != 1:
        raise ValueError("group_cross_entropy currently expects one unpadded sequence")
    shifted = logits[0, :-1].float()
    shifted_labels = labels[0, 1:]
    valid = shifted_labels != -100
    per_token = F.cross_entropy(shifted, shifted_labels, reduction="none", ignore_index=-100)
    target_start = int(torch.nonzero(labels[0] != -100, as_tuple=False)[0].item())
    target_shares = list(shares)
    if len(target_shares) != len(labels[0]) - target_start:
        raise ValueError("target token groups do not align with supervised labels")
    out: dict[str, tuple[torch.Tensor | None, float]] = {}
    for group in LOSS_GROUPS:
        group_weights = torch.zeros_like(per_token)
        for offset, share in enumerate(target_shares):
            absolute = target_start + offset
            shifted_index = absolute - 1
            if shifted_index >= 0 and shifted_index < group_weights.numel():
                group_weights[shifted_index] = float(share.get(group, 0.0))
        group_weights *= valid.to(group_weights.dtype)
        mass = group_weights.sum()
        out[group] = ((per_token * group_weights).sum() / mass if float(mass.detach()) > 0 else None,
                      float(mass.detach()))
    return out


def masked_kl_divergence(student_logits: torch.Tensor, reference_logits: torch.Tensor,
                         labels: torch.Tensor) -> torch.Tensor:
    """Optional same-context KL(student || frozen reference) over target tokens."""
    if student_logits.shape != reference_logits.shape or student_logits.shape[:2] != labels.shape:
        raise ValueError("student/reference logits and labels must have matching shapes")
    mask = labels[:, 1:] != -100
    if not bool(mask.any()):
        raise ValueError("labels contain no supervised causal target tokens")
    student_logp = student_logits[:, :-1].float().log_softmax(dim=-1)
    reference_prob = reference_logits[:, :-1].detach().float().softmax(dim=-1)
    per_token = F.kl_div(student_logp, reference_prob, reduction="none").sum(dim=-1)
    return per_token[mask].mean()
