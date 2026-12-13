# SPDX-License-Identifier: Apache-2.0
"""Experimental full-model one-step PTQ1_0 LoRA smoke on a single L4.

This is deliberately separate from the M3 corpus pipeline. It loads the actual
PrismML GGUF through frozen packed layers and updates LoRA only in blocks 60-63.
"""
import json
import math
import os
from pathlib import Path

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


MODEL = Path(os.environ.get("TERNARYPEFT_BASE_GGUF", "/content/models/bonsai-ptq1/Ternary-Bonsai-2.5-27B-PTQ1_0.gguf"))
OUT = Path(os.environ.get("TERNARYPEFT_OUTPUT", "/content/ternarypeft-run"))
PACKED_CACHE = Path(os.environ.get("TERNARYPEFT_PACKED_CACHE", "/content/native-bonsai-packed-cache.safetensors"))
MODEL_REVISION = "28a7093cc25bc151cc2b284c5570f12ce343fdcf"
TOKENIZER_REPO = os.environ.get("TERNARYPEFT_TOKENIZER", "prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit")
TOKENIZER_REVISION = os.environ.get("TERNARYPEFT_TOKENIZER_REVISION", "aa432fd0e17612f6684e728d4d3c42b6656bcabb")
DEFAULT_UNPACK_GROUPS_PER_CHUNK = 8


def install_ptq_enum():
    import gguf.constants as gc
    import gguf.quants as gq
    import gguf.gguf_reader as gr
    enum = gc.GGMLQuantizationType
    member = enum._value2member_map_.get(143)
    if member is None:
        member = int.__new__(enum, 143)
        object.__setattr__(member, "_name_", "PTQ1_0")
        object.__setattr__(member, "_value_", 143)
        enum._value2member_map_[143] = member
        enum._member_map_["PTQ1_0"] = member
    gc.GGML_QUANT_SIZES[member] = (128, 28)
    gq.quant_shape_to_byte_shape.__globals__["GGML_QUANT_SIZES"][member] = (128, 28)
    gr.GGML_QUANT_SIZES[member] = (128, 28)


def fwht(x, signs, block, inverse=False):
    shape = x.shape
    if not block:
        return x
    if shape[-1] % block:
        raise ValueError(f"Hadamard width {shape[-1]} is not divisible by {block}")
    y = x.float()
    if not inverse:
        y = y * signs.float()
    y = y.reshape(-1, block)
    h = 1
    while h < block:
        y = y.reshape(-1, block // (2 * h), 2, h)
        a, b = y[:, :, 0, :], y[:, :, 1, :]
        y = torch.stack((a + b, a - b), dim=2).reshape(-1, block)
        h *= 2
    y = y.reshape(shape) / math.sqrt(block)
    if inverse:
        y = y * signs.float()
    return y.to(x.dtype)


def unpack(packed, scales, biases):
    rows, words = packed.shape
    shifts = (2 * torch.arange(16, device=packed.device, dtype=torch.int64)).view(1, 1, 16)
    codes = ((packed.to(torch.int64).unsqueeze(-1) >> shifts) & 3).reshape(rows, words * 16)
    codes = codes.reshape(rows, -1, 128).to(torch.float32)
    return (codes * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)).reshape(rows, -1)


def set_unpack_groups_per_chunk(value: int) -> None:
    global DEFAULT_UNPACK_GROUPS_PER_CHUNK
    if int(value) < 1:
        raise ValueError("unpack groups per chunk must be positive")
    DEFAULT_UNPACK_GROUPS_PER_CHUNK = int(value)


def unpack_to_dtype(packed, scales, biases, dtype=torch.bfloat16, groups_per_chunk=None):
    """Restore PTQ1_0 blocks into the compute dtype without a full FP32 matrix.

    Dequant arithmetic stays FP32 within each small group to preserve the old
    ``unpack(...).to(dtype)`` rounding exactly; only the full matrix is stored
    in BF16/FP16. This bounds the temporary by rows x groups_per_chunk x 128.
    """
    rows, words = packed.shape
    width = words * 16
    if width % 128:
        raise ValueError(f"PTQ1_0 matrix width must be divisible by 128, got {width}")
    groups_per_chunk = DEFAULT_UNPACK_GROUPS_PER_CHUNK if groups_per_chunk is None else int(groups_per_chunk)
    if groups_per_chunk < 1:
        raise ValueError("groups_per_chunk must be positive")
    groups = width // 128
    output = torch.empty((rows, width), device=packed.device, dtype=dtype)
    shifts = (2 * torch.arange(16, device=packed.device, dtype=torch.int64)).view(1, 1, 16)
    for group_lo in range(0, groups, groups_per_chunk):
        group_hi = min(group_lo + groups_per_chunk, groups)
        word_lo, word_hi = group_lo * 8, group_hi * 8
        encoded = packed[:, word_lo:word_hi].to(torch.int64).unsqueeze(-1)
        codes = ((encoded >> shifts) & 3).reshape(rows, group_hi - group_lo, 128)
        values = (codes.to(torch.float32) * scales[:, group_lo:group_hi].float().unsqueeze(-1)
                  + biases[:, group_lo:group_hi].float().unsqueeze(-1))
        output[:, group_lo * 128:group_hi * 128] = values.reshape(rows, -1).to(dtype)
    return output


class FrozenMatmul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, packed, scales, biases, signs, block):
        xr = fwht(x, signs, block)
        if packed.shape[0] <= 32768:
            y = F.linear(xr, unpack_to_dtype(packed, scales, biases, x.dtype))
        else:
            chunks = []
            for lo in range(0, packed.shape[0], 8192):
                hi = min(lo + 8192, packed.shape[0])
                w = unpack_to_dtype(packed[lo:hi], scales[lo:hi], biases[lo:hi], x.dtype)
                chunks.append(F.linear(xr, w))
                del w
            y = torch.cat(chunks, dim=-1)
        if x.requires_grad:
            ctx.save_for_backward(packed, scales, biases, signs)
            ctx.block = block
            ctx.x_dtype = x.dtype
            ctx.has_input_grad = True
        else:
            ctx.save_for_backward()
            ctx.has_input_grad = False
        return y

    @staticmethod
    def backward(ctx, grad_y):
        if not ctx.has_input_grad:
            return None, None, None, None, None, None
        packed, scales, biases, signs = ctx.saved_tensors
        if packed.shape[0] <= 32768:
            w = unpack_to_dtype(packed, scales, biases, grad_y.dtype)
            grad_rot = F.linear(grad_y, w.T)
        else:
            grad_rot = None
            for lo in range(0, packed.shape[0], 8192):
                hi = min(lo + 8192, packed.shape[0])
                w = unpack_to_dtype(packed[lo:hi], scales[lo:hi], biases[lo:hi], grad_y.dtype)
                part = F.linear(grad_y[..., lo:hi], w.T)
                grad_rot = part if grad_rot is None else grad_rot + part
                del w, part
        if ctx.block:
            grad_x = fwht(grad_rot, torch.ones_like(signs), ctx.block) * signs.to(grad_rot.dtype)
        else:
            grad_x = grad_rot
        return grad_x.to(ctx.x_dtype), None, None, None, None, None


class PackedLinear(nn.Module):
    def __init__(self, out_features, in_features, block=0, signs=None, rank=0, alpha=16):
        super().__init__()
        dev = "meta"
        self.register_buffer("packed", torch.empty((out_features, in_features // 16), dtype=torch.uint32, device=dev))
        self.register_buffer("scales", torch.empty((out_features, in_features // 128), dtype=torch.float16, device=dev))
        self.register_buffer("biases", torch.empty((out_features, in_features // 128), dtype=torch.float16, device=dev))
        self.register_buffer("signs", torch.empty((in_features,), dtype=torch.float16, device=dev) if block else torch.empty((0,), dtype=torch.float16, device=dev))
        self.block = int(block)
        self.scale = float(alpha) / rank if rank else 0.0
        self.rank = int(rank)
        self.adapter_name: str | None = None
        if rank:
            self.A = nn.Linear(in_features, rank, bias=False, device="meta", dtype=torch.bfloat16)
            self.B = nn.Linear(rank, out_features, bias=False, device="meta", dtype=torch.bfloat16)
        else:
            self.A = None
            self.B = None

    def init_lora(self):
        if self.rank:
            nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.B.weight)

    def add_adapter(self, name: str, rank: int, alpha: float, dtype=torch.bfloat16):
        if self.rank:
            raise RuntimeError("this experimental layer currently supports one active trainable adapter")
        device = self.packed.device
        self.A = nn.Linear(self.packed.shape[1] * 16, rank, bias=False, device=device, dtype=dtype)
        self.B = nn.Linear(rank, self.packed.shape[0], bias=False, device=device, dtype=dtype)
        self.rank = int(rank)
        self.scale = float(alpha) / rank
        self.adapter_name = name
        self.init_lora()

    def forward(self, x):
        base = FrozenMatmul.apply(x, self.packed, self.scales, self.biases, self.signs, self.block)
        if self.rank:
            base = base + self.scale * self.B(self.A(x))
        return base


class PackedEmbedding(nn.Module):
    def __init__(self, vocab_size, width, block, signs):
        super().__init__()
        self.register_buffer("packed", torch.empty((vocab_size, width // 16), dtype=torch.uint32, device="meta"))
        self.register_buffer("scales", torch.empty((vocab_size, width // 128), dtype=torch.float16, device="meta"))
        self.register_buffer("biases", torch.empty((vocab_size, width // 128), dtype=torch.float16, device="meta"))
        self.register_buffer("signs", torch.empty((width,), dtype=torch.float16, device="meta"))
        self.block = int(block)

    def forward(self, ids):
        # CUDA does not implement advanced indexing for uint32 tensors; reinterpret
        # the same bit pattern as int32 before the lookup, then unpack as int64.
        p = self.packed.view(torch.int32)[ids]
        s = self.scales[ids]
        b = self.biases[ids]
        shape = ids.shape
        out = unpack_to_dtype(p.reshape(-1, p.shape[-1]), s.reshape(-1, s.shape[-1]),
                              b.reshape(-1, b.shape[-1]), torch.bfloat16)
        out = out.reshape(*shape, -1)
        return fwht(out, self.signs, self.block, inverse=True)


def module_at(root, path):
    obj = root
    for part in path.split("."):
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    return obj


def set_module(root, path, value):
    if "." not in path:
        setattr(root, path, value)
        return
    parent, name = path.rsplit(".", 1)
    setattr(module_at(root, parent), name, value)


def mapping_for(reader, *, device="cuda"):
    fields = {k: v.contents() for k, v in reader.fields.items()}
    g = lambda key: fields["qwen35." + key]
    nv, nk = int(g("ssm.time_step_rank")), int(g("ssm.group_count"))
    hd, hk = int(g("ssm.inner_size")) // nv, int(g("ssm.state_size"))
    block = int(fields["prism.hadamard.block_size"])
    widths = list(fields["prism.hadamard.sign_widths"])
    values = list(fields["prism.hadamard.sign_values"])
    signs = {}
    offset = 0
    for width in widths:
        signs[int(width)] = torch.tensor(values[offset:offset + width], dtype=torch.float16, device=device)
        offset += width
    quantized = {}
    tensor_targets = {}
    stem_map = {
        "attn_norm.weight": "input_layernorm.weight",
        "post_attention_norm.weight": "post_attention_layernorm.weight",
        "ffn_gate.weight": "mlp.gate_proj.weight",
        "ffn_up.weight": "mlp.up_proj.weight",
        "ffn_down.weight": "mlp.down_proj.weight",
        "attn_q.weight": "self_attn.q_proj.weight",
        "attn_k.weight": "self_attn.k_proj.weight",
        "attn_v.weight": "self_attn.v_proj.weight",
        "attn_output.weight": "self_attn.o_proj.weight",
        "attn_q_norm.weight": "self_attn.q_norm.weight",
        "attn_k_norm.weight": "self_attn.k_norm.weight",
        "attn_qkv.weight": "linear_attn.in_proj_qkv.weight",
        "attn_gate.weight": "linear_attn.in_proj_z.weight",
        "ssm_alpha.weight": "linear_attn.in_proj_a.weight",
        "ssm_beta.weight": "linear_attn.in_proj_b.weight",
        "ssm_out.weight": "linear_attn.out_proj.weight",
        "ssm_norm.weight": "linear_attn.norm.weight",
        "ssm_a": "linear_attn.A_log",
        "ssm_dt.bias": "linear_attn.dt_bias",
        "ssm_conv1d.weight": "linear_attn.conv1d.weight",
    }
    global_map = {"output.weight": "lm_head.weight", "output_norm.weight": "model.norm.weight", "token_embd.weight": "model.embed_tokens.weight"}

    def vperm(unit):
        return np.arange(nv * unit).reshape(nv // nk, nk, unit).transpose(1, 0, 2).reshape(-1)

    def reorder(a, stem):
        if nv == nk:
            return a
        if stem == "attn_qkv.weight":
            qk = 2 * nk * hk
            return np.concatenate([a[:qk], a[qk:][vperm(hd)]], axis=0)
        if stem == "attn_gate.weight":
            return a[vperm(hd)]
        if stem in ("ssm_alpha.weight", "ssm_beta.weight", "ssm_a", "ssm_dt.bias"):
            return a[vperm(1)]
        if stem == "ssm_conv1d.weight":
            qk = 2 * nk * hk
            return np.concatenate([a[:qk], a[qk:][vperm(hd)]], axis=0)
        return a

    for t in reader.tensors:
        if t.name in global_map:
            target, stem = global_map[t.name], t.name
        elif t.name.startswith("blk."):
            _, idx, stem = t.name.split(".", 2)
            target = f"model.layers.{idx}." + stem_map[stem]
        else:
            raise ValueError(f"unmapped tensor {t.name}")
        tensor_targets[t.name] = (target, stem)
        if t.tensor_type.name == "PTQ1_0":
            shape = tuple(int(n) for n in t.shape[::-1])
            quantized[target] = (shape, t.name)
    return fields, signs, block, quantized, tensor_targets, reorder


def load_model(config_path: str | Path, *, model_path: str | Path | None = None, rank: int = 8, alpha: int = 16,
               target_last_blocks: int = 4, target_modules: tuple[str, ...] = ("gate_proj", "up_proj", "down_proj"),
               tokenizer_path: str | Path | None = None, packed_cache_path: str | Path | None = None,
               skip_prefix_layers: int = 0):
    """Load the pinned Bonsai PTQ1_0 base for teacher-forced training only."""
    from accelerate import init_empty_weights
    from transformers import AutoTokenizer
    from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5TextConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    from gguf import GGUFReader
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for this experimental loader")
    install_ptq_enum()
    model_path = Path(model_path) if model_path else MODEL
    reader = GGUFReader(str(model_path))
    # Hadamard sign vectors are tiny and remain on CUDA in either loading mode.
    fields, signs, block, quantized, targets, reorder = mapping_for(reader, device="cuda")
    config_data = json.loads(Path(config_path).read_text(encoding="utf-8"))
    text_config = config_data.get("text_config", config_data)
    text_config = dict(text_config)
    text_config["model_type"] = "qwen3_5_text"
    text_config["architectures"] = ["Qwen3_5ForCausalLM"]
    text_config["tie_word_embeddings"] = False
    config = Qwen3_5TextConfig(**text_config)
    first_trainable = len(config.layer_types) - target_last_blocks
    skip_prefix_layers = int(skip_prefix_layers)
    if skip_prefix_layers == -1:
        skip_prefix_layers = first_trainable
    if skip_prefix_layers < 0 or skip_prefix_layers >= len(config.layer_types):
        raise ValueError("skip_prefix_layers must be in [0, layer_count)")
    if skip_prefix_layers and skip_prefix_layers != first_trainable:
        raise ValueError("suffix-only loading requires the skipped prefix to end at the adapter boundary")
    old_default_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with init_empty_weights():
            model = Qwen3_5ForCausalLM(config)
            for target, (shape, src_name) in quantized.items():
                if target == "model.embed_tokens.weight":
                    set_module(model, "model.embed_tokens", PackedEmbedding(shape[0], shape[1], block, signs[shape[1]]))
                else:
                    out_features, in_features = shape
                    folded = src_name in set(fields["prism.hadamard.weight_names"])
                    layer_index = int(target.split(".")[2]) if target.startswith("model.layers.") else -1
                    module_leaf = target.rsplit(".", 2)[-2]
                    use_lora = layer_index >= first_trainable and module_leaf in target_modules
                    packed = PackedLinear(out_features, in_features, block if folded else 0,
                                          signs.get(in_features) if folded else None,
                                          rank=rank if use_lora else 0, alpha=alpha)
                    set_module(model, target.rsplit(".", 1)[0], packed)
    finally:
        torch.set_default_dtype(old_default_dtype)
    # Suffix-only mode deliberately leaves the frozen prefix tensors on CPU.
    # Activation-cache training feeds hidden states at the boundary, so those
    # modules are bypassed and need not be materialized on the GPU at all.
    model.to_empty(device="cpu" if skip_prefix_layers else "cuda")
    if skip_prefix_layers:
        for layer in model.model.layers[skip_prefix_layers:]:
            layer.to("cuda")
        for name, child in model.model.named_children():
            if name not in ("embed_tokens", "layers"):
                child.to("cuda")
        model.lm_head.to("cuda")
    for module in model.modules():
        if isinstance(module, PackedLinear): module.init_lora()

    from .ptq_codec import transcode
    cached = None
    packed_cache = Path(packed_cache_path) if packed_cache_path else PACKED_CACHE
    if packed_cache.is_file() and skip_prefix_layers:
        # Safetensors are read one tensor at a time; don't inflate the full
        # packed model into RAM/GPU when only the trainable suffix is needed.
        from safetensors import safe_open
        modules = dict(model.named_modules())
        with safe_open(str(packed_cache), framework="pt", device="cpu") as sf:
            for name in sf.keys():
                module_name, key = name.rsplit(".", 1)
                module = modules.get(module_name)
                if module is None or not isinstance(module, (PackedLinear, PackedEmbedding)):
                    continue
                target_buffer = getattr(module, key, None)
                if not isinstance(target_buffer, torch.Tensor) or target_buffer.device.type != "cuda":
                    continue
                target_buffer.copy_(sf.get_tensor(name).to(device="cuda", dtype=target_buffer.dtype))
        cached = "suffix-loaded"
    elif packed_cache.is_file():
        from safetensors.torch import load_file
        cached = load_file(str(packed_cache), device="cpu")
        for name, module in model.named_modules():
            if isinstance(module, (PackedLinear, PackedEmbedding)):
                for key in ("packed", "scales", "biases", "signs"):
                    full = name + "." + key
                    if full in cached:
                        getattr(module, key).copy_(cached[full].to(device="cuda", dtype=getattr(module, key).dtype))
    for tensor in reader.tensors:
        target, stem = targets[tensor.name]
        if skip_prefix_layers:
            if target == "model.embed_tokens.weight":
                continue
            if target.startswith("model.layers.") and int(target.split(".")[2]) < skip_prefix_layers:
                continue
        if tensor.tensor_type.name == "PTQ1_0":
            if cached is None:
                shape = tuple(int(n) for n in tensor.shape[::-1])
                arrays = tuple(reorder(a, stem) for a in transcode(tensor.data.tobytes(), shape, "PTQ1_0"))
                module = module_at(model, target.rsplit(".", 1)[0])
                module.packed = torch.from_numpy(np.asarray(arrays[0], dtype=np.uint32).copy()).to("cuda")
                module.scales = torch.from_numpy(np.asarray(arrays[1], dtype=np.float16).copy()).to("cuda")
                module.biases = torch.from_numpy(np.asarray(arrays[2], dtype=np.float16).copy()).to("cuda")
                if module.block: module.signs = signs[shape[1]]
        else:
            if tensor.tensor_type.name not in ("F32", "F16"):
                raise ValueError(f"unsupported auxiliary tensor dtype {tensor.tensor_type.name}: {tensor.name}")
            arr = reorder(np.asarray(tensor.data).copy(), stem)
            if stem.endswith("norm.weight") and stem != "ssm_norm.weight": arr = arr - 1.0
            if stem == "ssm_a": arr = np.log(-arr)
            if stem == "ssm_conv1d.weight": arr = arr[:, None, :]
            param = model.get_parameter(target)
            value = torch.from_numpy(np.ascontiguousarray(arr)).to(device="cuda", dtype=param.dtype)
            if tuple(value.shape) != tuple(param.shape):
                raise ValueError(f"tensor shape mismatch {tensor.name}: {tuple(value.shape)} != {tuple(param.shape)}")
            with torch.no_grad(): param.copy_(value)
    if cached is None and not skip_prefix_layers:
        from safetensors.torch import save_file
        cache = {}
        for name, module in model.named_modules():
            if isinstance(module, (PackedLinear, PackedEmbedding)):
                for key in ("packed", "scales", "biases", "signs"):
                    cache[name + "." + key] = getattr(module, key).detach().cpu().contiguous()
        packed_cache.parent.mkdir(parents=True, exist_ok=True)
        save_file(cache, str(packed_cache))
    del cached
    import gc
    gc.collect(); torch.cuda.empty_cache()
    model.eval()
    for param in model.parameters(): param.requires_grad_(False)
    trainable: list[torch.nn.Parameter] = []
    for module in model.modules():
        if isinstance(module, PackedLinear) and module.rank:
            module.A.weight.requires_grad_(True); module.B.weight.requires_grad_(True)
            trainable.extend((module.A.weight, module.B.weight))
    if tokenizer_path:
        tok_dir = str(tokenizer_path)
    else:
        from huggingface_hub import snapshot_download
        tok_dir = snapshot_download(TOKENIZER_REPO, revision=TOKENIZER_REVISION,
                                    allow_patterns=["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"])
    tokenizer = AutoTokenizer.from_pretrained(tok_dir, trust_remote_code=False)
    return model, tokenizer, trainable, fields
