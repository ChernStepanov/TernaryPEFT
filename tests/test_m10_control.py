# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import re
from pathlib import Path
import pytest
from scripts.evaluate_m10_protocol_control import repeat_guard_passes

ROOT = Path(__file__).resolve().parents[1]
CONTROL = ROOT / "experiments/m10/protocol-control"


def load(split):
    return [json.loads(line) for line in (CONTROL / f"protocol-{split}.jsonl").read_text(encoding="utf-8").splitlines()]


def test_frozen_protocol_control_is_balanced_exact_and_split_clean():
    if not (CONTROL / "protocol-manifest.json").is_file():
        pytest.skip("M10 control corpus is experiment data and is intentionally excluded from package releases")
    manifest_path = CONTROL / "protocol-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    payloads = set()
    labels = set(manifest["labels"])
    for split, expected_count in (("train", 32), ("validation", 8), ("test", 12)):
        rows = load(split)
        assert len(rows) == expected_count
        assert hashlib.sha256((CONTROL / f"protocol-{split}.jsonl").read_bytes()).hexdigest() == manifest["files"][f"protocol-{split}.jsonl"]["sha256"]
        counts = {label: 0 for label in labels}
        for row in rows:
            assert row["messages"][0]["role"] == "system"
            assert row["messages"][1]["role"] == "user"
            label = row["metadata"]["expected_label"]
            payload = row["metadata"]["payload"]
            assert label in labels and payload not in payloads
            payloads.add(payload); counts[label] += 1
            if label == "neutral":
                assert row["target"] == payload
            else:
                assert row["target"] == f'<emotion type="{label}">{payload}</emotion>'
                assert row["target"].count("<emotion") == row["target"].count("</emotion>") == 1
                assert re.sub(r'<emotion type="[a-z_]+">([\s\S]*)</emotion>', r"\1", row["target"]) == payload
        assert max(counts.values()) - min(counts.values()) <= 1


def test_grammar_lists_every_controlled_emotion_and_neutral():
    grammar = (ROOT / "examples/grammars/emotion-optional.gbnf").read_text(encoding="utf-8")
    labels = re.search(r'^label ::= (.+)$', grammar, re.M).group(1)
    parsed = set(re.findall(r'"([a-z]+)"', labels))
    assert parsed == {"happy", "sad", "angry", "surprised", "fear", "disgust", "questioning", "skeptical",
                     "confused", "thinking", "curious", "attentive", "amused", "ironic", "concerned",
                     "embarrassed", "disappointed", "confident"}
    assert "root ::= neutral | tagged" in grammar


def test_repeat_guard_detects_repeated_character_and_phrase_loops():
    assert not repeat_guard_passes("haaaaaaaaaaa")
    assert not repeat_guard_passes("the answer is repeated the answer is repeated the answer is repeated the answer is repeated")
    assert repeat_guard_passes("Repeat the line once. Repeat the line once.")
