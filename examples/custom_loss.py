# SPDX-License-Identifier: Apache-2.0
"""Use TernaryModel with a user-defined differentiable objective."""
import torch
import torch.nn.functional as F

from ternarypeft import TernaryModel


model = TernaryModel.from_gguf(
    "/content/models/bonsai-ptq1/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf",
    config_path="/content/models/bonsai-hf/config.json",
    tokenizer_path="/content/models/bonsai-tokenizer",
)
model.add_adapter(name="custom-objective", rank=8, alpha=16, layers="last:4",
                  targets=("gate_proj", "up_proj", "down_proj"))
optimizer = torch.optim.AdamW(model.trainable_parameters(), lr=5e-5)

# A caller can use logits, hidden states and any PyTorch-compatible objective.
# This example's labels contain -100 wherever the token is not supervised.
input_ids = torch.tensor([[1, 42, 87, 2]], device="cuda")
labels = torch.tensor([[-100, -100, 87, 2]], device="cuda")
outputs = model(input_ids=input_ids, use_cache=False)
logits = outputs.logits[:, :-1].contiguous()
shifted_labels = labels[:, 1:].contiguous()
loss = F.cross_entropy(logits.view(-1, logits.size(-1)), shifted_labels.view(-1), ignore_index=-100)
optimizer.zero_grad(set_to_none=True)
loss.backward()
optimizer.step()
