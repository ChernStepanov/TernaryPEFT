# SPDX-License-Identifier: Apache-2.0
import json

from ternarypeft.export import export_checkpoint


def test_export_uses_explicit_base_config_without_environment(tmp_path, monkeypatch):
    monkeypatch.delenv("TERNARYPEFT_CONFIG", raising=False)
    config = tmp_path / "model-config.json"
    config.write_text(json.dumps({"text_config": {"hidden_size": 128}}), encoding="utf-8")
    output = tmp_path / "out" / "adapter.gguf"
    output.parent.mkdir()

    result = export_checkpoint(
        tmp_path / "checkpoint",
        config,
        tmp_path / "prism",
        output,
        dry_run=True,
    )

    assert result == output
    metadata = json.loads(
        (output.parent / "hf-base-metadata" / "config.json").read_text(encoding="utf-8")
    )
    assert metadata["hidden_size"] == 128
    assert metadata["mtp_num_hidden_layers"] == 1
