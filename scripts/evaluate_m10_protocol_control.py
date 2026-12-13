# SPDX-License-Identifier: Apache-2.0
#!/usr/bin/env python3
"""Score native PrismML outputs against the frozen M10.2 protocol control."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

OPEN = re.compile(r'^<emotion type="([a-z_]+)">([\s\S]*)</emotion>$')
REPEAT = re.compile(r'(\S)\1{7,}')
WORD = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def repeat_guard_passes(text: str) -> bool:
    if REPEAT.search(text):
        return False
    tokens = WORD.findall(text.casefold())
    for width in range(1, 9):
        if width * 4 > len(tokens):
            break
        for start in range(len(tokens) - width * 4 + 1):
            unit = tokens[start:start + width]
            repeats = 1
            while tokens[start + repeats * width:start + (repeats + 1) * width] == unit:
                repeats += 1
            if repeats >= 4:
                return False
    return True


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--native-results", required=True, type=Path,
                        help="TernaryPEFT native_eval report JSON")
    parser.add_argument("--variant", default="base", help="native_eval variant to score (base or speech for an adapter run)")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    examples = {row["id"]: row for row in read_jsonl(args.dataset)}
    report = json.loads(args.native_results.read_text(encoding="utf-8"))
    results = {row["id"]: row for row in report.get("results", []) if row.get("variant") == args.variant}
    scored = []
    for example_id, example in examples.items():
        result = results.get(example_id)
        if not result:
            scored.append({"id": example_id, "missing": True})
            continue
        text = result.get("text", "")
        expected_label = example["metadata"]["expected_label"]
        payload = example["metadata"]["payload"]
        if expected_label == "neutral":
            label_ok = text == payload
            structure_ok = "<emotion" not in text and "</emotion>" not in text
            payload_ok = text == payload
        else:
            match = OPEN.fullmatch(text)
            label_ok = bool(match and match.group(1) == expected_label)
            structure_ok = bool(match and len(re.findall(r'<emotion\b', text)) == 1
                                 and text.count("</emotion>") == 1
                                 and "<emotion" not in match.group(2))
            payload_ok = bool(match and match.group(2) == payload)
        scored.append({
            "id": example_id, "expected_label": expected_label,
            "exact_match": text == example["target"], "label_correct": label_ok,
            "structure_correct": structure_ok, "payload_preserved": payload_ok,
            "terminated": result.get("finish_reason") == "stop",
            "repeat_guard_pass": repeat_guard_passes(text),
            "finish_reason": result.get("finish_reason"), "text": text,
        })
    total = len(examples)
    summary = {key: sum(bool(row.get(key)) for row in scored) for key in
               ("exact_match", "label_correct", "structure_correct", "payload_preserved", "terminated", "repeat_guard_pass")}
    out = {"dataset": str(args.dataset), "native_results": str(args.native_results),
           "count": total, "scored_count": sum(not row.get("missing") for row in scored),
           "summary": summary, "rows": scored,
           "note": "Mechanical formatting control only; not a measure of emotion understanding."}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"count": total, "summary": summary, "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
