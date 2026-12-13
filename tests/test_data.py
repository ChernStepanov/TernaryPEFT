# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path

from ternarypeft.data import encode_target_only, load_jsonl


class FakeTokenizer:
    eos_token_id = 13

    def apply_chat_template(self, messages, tokenize, add_generation_prompt, **kwargs):
        # The full chat includes EOS and the template's presentation newline.
        return [10, 11] if add_generation_prompt else [10, 11, 12, 13, 14]


class DatasetTests(unittest.TestCase):
    def test_generic_sft_row_and_target_only_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text(json.dumps({"id": "x", "messages": [{"role": "system", "content": "Be concise."},
                                                                    {"role": "user", "content": "Question?"}],
                                      "target": "Answer."}) + "\n")
            row = load_jsonl(path)[0]
            ids, labels = encode_target_only(FakeTokenizer(), row)
            self.assertEqual(ids, [10, 11, 12, 13])
            self.assertEqual(labels, [-100, -100, 12, 13])

    def test_rejects_non_user_final_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.jsonl"
            path.write_text(json.dumps({"id": "x", "messages": [{"role": "assistant", "content": "bad"}],
                                      "target": "Answer."}) + "\n")
            with self.assertRaises(ValueError): load_jsonl(path)

if __name__ == "__main__": unittest.main()
