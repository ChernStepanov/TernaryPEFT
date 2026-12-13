# SPDX-License-Identifier: Apache-2.0
"""Generic chat SFT JSONL reader; intentionally knows nothing about TalkingHead."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class SFTExample:
    example_id: str
    messages: tuple[dict[str, str], ...]
    target: str
    metadata: dict[str, Any]


def load_jsonl(path: str | Path) -> list[SFTExample]:
    examples: list[SFTExample] = []
    seen: set[str] = set()
    with Path(path).open(encoding="utf-8") as source:
        for line_no, line in enumerate(source, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            example_id = str(row.get("id", line_no))
            messages = row.get("messages", row.get("history"))
            target = row.get("target", row.get("assistant", row.get("speech_response")))
            if not isinstance(messages, list) or not messages:
                raise ValueError(f"line {line_no}: messages must be a non-empty array")
            if not isinstance(target, str) or not target.strip():
                raise ValueError(f"line {line_no}: target must be non-empty text")
            if messages[-1].get("role") != "user":
                raise ValueError(f"line {line_no}: final context message must be from user")
            expected = "user"
            normalized = []
            for index, message in enumerate(messages):
                role, content = message.get("role"), message.get("content")
                if index == 0 and role == "system":
                    if not isinstance(content, str) or not content.strip():
                        raise ValueError(f"line {line_no}: system content must be non-empty text")
                    normalized.append({"role": role, "content": content})
                    continue
                if role != expected or not isinstance(content, str) or not content.strip():
                    raise ValueError(f"line {line_no}: invalid alternating chat messages")
                normalized.append({"role": role, "content": content})
                expected = "assistant" if expected == "user" else "user"
            if example_id in seen:
                raise ValueError(f"duplicate example id: {example_id}")
            seen.add(example_id)
            metadata = {k: v for k, v in row.items() if k not in {"id", "messages", "history", "target", "assistant", "speech_response"}}
            examples.append(SFTExample(example_id, tuple(normalized), target, metadata))
    if not examples:
        raise ValueError("dataset is empty")
    return examples


def encode_target_only(tokenizer: Any, example: SFTExample, max_length: int | None = None) -> tuple[list[int], list[int]]:
    # Keep both sides in the same no-thinking template mode. Qwen's template
    # otherwise inserts a hidden <think> prefix only on the generation prompt,
    # which makes target-only masks misalign even though the visible text fits.
    template_options = {"enable_thinking": False}
    prefix = tokenizer.apply_chat_template(list(example.messages), tokenize=True, add_generation_prompt=True,
                                           **template_options)
    full_messages = [*example.messages, {"role": "assistant", "content": example.target}]
    full = tokenizer.apply_chat_template(full_messages, tokenize=True, add_generation_prompt=False,
                                         **template_options)
    if hasattr(prefix, "keys"): prefix = prefix["input_ids"]
    if hasattr(full, "keys"): full = full["input_ids"]
    if hasattr(prefix, "tolist"): prefix = prefix.tolist()
    if hasattr(full, "tolist"): full = full.tolist()
    if prefix and isinstance(prefix[0], list): prefix = prefix[0]
    if full and isinstance(full[0], list): full = full[0]
    prefix, full = list(map(int, prefix)), list(map(int, full))
    if full[:len(prefix)] != prefix:
        raise ValueError(f"chat template prompt/completion prefix mismatch for {example.example_id}")
    # Qwen's template appends a presentation newline after the assistant's
    # end-of-turn token. PrismML stops at the end-of-turn token, so supervising
    # that unreachable post-terminal newline trains a token the decoder should
    # never emit. Keep the terminal token itself supervised, and drop only the
    # template suffix after its final occurrence.
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is None or int(eos_id) not in full[len(prefix):]:
        raise ValueError(f"assistant target has no EOS/end-of-turn token for {example.example_id}")
    terminal_pos = len(prefix) + max(i for i, token_id in enumerate(full[len(prefix):], start=0)
                                     if token_id == int(eos_id))
    full = full[:terminal_pos + 1]
    if len(full) <= len(prefix):
        raise ValueError(f"no supervised target tokens for {example.example_id}")
    if max_length is not None and len(full) > max_length:
        raise ValueError(f"example {example.example_id} is {len(full)} tokens, exceeds max_length={max_length}")
    labels = [-100] * len(prefix) + full[len(prefix):]
    return full, labels
