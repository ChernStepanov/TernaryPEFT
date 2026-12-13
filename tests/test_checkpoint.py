# SPDX-License-Identifier: Apache-2.0
import json
import random
import numpy as np
import pytest
import torch
from torch import nn
import torch.nn.functional as F

from ternarypeft.bonsai_runtime import PackedLinear
from ternarypeft.checkpoint import (load_training_checkpoint, save_checkpoint,
                                    validate_checkpoint)


class TinyPackedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = PackedLinear(128, 128).to_empty(device="cpu")
        self.proj.packed.zero_()
        self.proj.scales.zero_()
        self.proj.biases.zero_()
        self.proj.add_adapter("test", rank=2, alpha=4)

    def forward(self, token_ids):
        hidden = F.one_hot(token_ids, num_classes=128).to(torch.bfloat16)
        return self.proj(hidden).float()


def batch(step):
    ids = torch.tensor([[step % 7 + 1, step % 11 + 12, 4, 17]], dtype=torch.long)
    labels = ids.clone()
    return ids, labels


def optimize(model, optimizer, start, stop):
    model.train()
    for step in range(start, stop):
        ids, labels = batch(step)
        optimizer.zero_grad(set_to_none=True)
        logits = model(ids)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, 128), labels[:, 1:].reshape(-1))
        loss.backward()
        optimizer.step()


def make_model_optimizer():
    model = TinyPackedModel()
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=5e-5)
    return model, optimizer


def test_continuous_training_matches_interrupted_resume(tmp_path):
    torch.manual_seed(29)
    random.seed(29)
    np.random.seed(29)
    full, full_opt = make_model_optimizer()
    optimize(full, full_opt, 0, 6)

    torch.manual_seed(29)
    random.seed(29)
    np.random.seed(29)
    interrupted, interrupted_opt = make_model_optimizer()
    optimize(interrupted, interrupted_opt, 0, 3)
    run_config = {"dataset": "fixed-sha", "lr": 5e-5, "seed": 29}
    checkpoint_dir = tmp_path / "checkpoint-00003"
    save_checkpoint(interrupted, interrupted_opt, checkpoint_dir,
                    {"step": 3, "sampler": {"epoch": 0, "position": 3}},
                    {"r": 2, "lora_alpha": 4}, run_config=run_config)
    manifest = validate_checkpoint(checkpoint_dir)
    assert manifest["step"] == 3

    resumed, resumed_opt = make_model_optimizer()
    state = load_training_checkpoint(resumed, resumed_opt, checkpoint_dir,
                                     expected_run_config=run_config)
    assert state["step"] == 3
    optimize(resumed, resumed_opt, 3, 6)
    torch.testing.assert_close(full.proj.A.weight, resumed.proj.A.weight, rtol=0, atol=0)
    torch.testing.assert_close(full.proj.B.weight, resumed.proj.B.weight, rtol=0, atol=0)
    for left, right in zip(full_opt.state.values(), resumed_opt.state.values()):
        for key in left:
            if isinstance(left[key], torch.Tensor):
                torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
            else:
                assert left[key] == right[key]


def test_corrupt_checkpoint_and_config_mismatch_are_detected(tmp_path):
    torch.manual_seed(3)
    model, optimizer = make_model_optimizer()
    optimize(model, optimizer, 0, 1)
    directory = tmp_path / "checkpoint"
    run_config = {"dataset": "fixed-sha"}
    save_checkpoint(model, optimizer, directory, {"step": 1}, {"r": 2}, run_config=run_config)

    other, other_optimizer = make_model_optimizer()
    with pytest.raises(ValueError, match="configuration differs"):
        load_training_checkpoint(other, other_optimizer, directory,
                                 expected_run_config={"dataset": "changed"})
    with (directory / "training_state.json").open("a") as f:
        f.write("broken")
    with pytest.raises(ValueError, match="corrupt"):
        validate_checkpoint(directory)


def test_atomic_checkpoint_never_overwrites_existing_directory(tmp_path):
    model, optimizer = make_model_optimizer()
    optimize(model, optimizer, 0, 1)
    directory = tmp_path / "checkpoint"
    save_checkpoint(model, optimizer, directory, {"step": 1}, {"r": 2})
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        save_checkpoint(model, optimizer, directory, {"step": 1}, {"r": 2})


def test_incomplete_checkpoint_is_rejected(tmp_path):
    bad = tmp_path / "not-checkpoint"
    bad.mkdir()
    (bad / "training_state.json").write_text(json.dumps({"step": 1}))
    with pytest.raises(ValueError, match="not a complete"):
        validate_checkpoint(bad)
