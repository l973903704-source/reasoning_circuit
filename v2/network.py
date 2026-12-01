"""Qwen 的只读激活采集、共享 CLT 和单标量移植前向。"""
from contextlib import ExitStack
from dataclasses import dataclass, field

import torch
from torch import nn


ROLES = ("operator", "operand", "answer")


class Batch:
    """右补齐；缺失角色为 -1，仅在有草稿的样本上取 operator / operand。"""
    def __init__(self, rows):
        self.rows = rows
        lengths = [len(r["ids"]) for r in rows]
        width = max(lengths)
        self.ids = torch.tensor([r["ids"] + [0] * (width - n) for r, n in zip(rows, lengths)], device="cuda")
        self.mask = torch.arange(width, device="cuda")[None, :] < torch.tensor(lengths, device="cuda")[:, None]
        self.pos = {role: torch.tensor([r["positions"].get(role, -1) for r in rows], device="cuda")
                    for role in ROLES}
        self.index = torch.arange(len(rows), device="cuda")

    def select(self, x, role):
        if role == "all":
            return x[self.mask]
        indices = self.pos[role]
        keep = indices >= 0
        return x[self.index[keep], indices[keep]]


class CLT(nn.Module):
    def __init__(self, layers, hidden, features, k):
        super().__init__()
        self.layers = tuple(layers)
        if not layers or list(layers) != sorted(set(layers)) or not 0 < k <= features:
            raise ValueError("Invalid CLT layers or Top-K")
        self.k = k
        self.enc = nn.ModuleDict({str(s): nn.Linear(hidden, features) for s in layers})
        self.bias = nn.ParameterDict({str(l): nn.Parameter(torch.zeros(hidden)) for l in layers})
        self.dec = nn.ModuleDict({f"{s}_{l}": nn.Linear(features, hidden, bias=False)
                                  for l in layers for s in layers if s <= l})

    def encode(self, s, x):
        dense = self.enc[str(s)](x.float()).relu()
        values, indices = dense.topk(self.k, dim=-1, sorted=False)
        return torch.zeros_like(dense).scatter(-1, indices, values)

    def decode(self, layer, features):
        y = self.bias[str(layer)]
        for s in self.layers:
            if s <= layer:
                y = y + self.dec[f"{s}_{layer}"](features[s])
        return y

    def forward(self, inputs):
        a = {s: self.encode(s, inputs[s]) for s in self.layers}
        return {l: self.decode(l, a) for l in self.layers}, a


@dataclass
class Patch:
    layer: int
    role: str
    feature: int
    values: torch.Tensor


@dataclass
class Trace:
    inputs: dict = field(default_factory=dict)
    targets: dict = field(default_factory=dict)
    features: dict = field(default_factory=dict)
    logits: torch.Tensor | None = None


@torch.no_grad()
def forward(model, batch, layers=(), clt=None, replace=False, patch=None, need_logits=True):
    """Trace 为本次调用私有；退出时即使抛错也移除所有 hook。"""
    trace = Trace()
    if patch is not None and (not replace or patch.layer not in layers):
        raise ValueError("A transplant requires a selected source layer in replacement mode")

    def before_norm(layer):
        def hook(module, args):
            # Qwen2 在注意力结果加回残差后，调用 post_attention_layernorm。
            x = args[0]
            trace.inputs[layer] = x
            if clt is not None:
                a = clt.encode(layer, x)
                if patch is not None and patch.layer == layer:
                    positions = batch.pos[patch.role]
                    if (positions < 0).any() or patch.values.shape != positions.shape:
                        raise ValueError("Invalid recipient position or donor batch")
                    # Top-K 后只赋值一个标量；不再次筛选，缓存影响所有 s→l 路径。
                    a[batch.index, positions, patch.feature] = patch.values
                trace.features[layer] = a
        return hook

    def after_mlp(layer):
        def hook(module, args, output):
            trace.targets[layer] = output
            if replace:
                return clt.decode(layer, trace.features).to(output.dtype)
        return hook

    with ExitStack() as hooks:
        for layer in layers:
            block = model.model.layers[layer]
            hooks.callback(block.post_attention_layernorm.register_forward_pre_hook(before_norm(layer)).remove)
            hooks.callback(block.mlp.register_forward_hook(after_mlp(layer)).remove)
        hidden = model.model(input_ids=batch.ids, attention_mask=batch.mask.long(),
                             use_cache=False, return_dict=True).last_hidden_state
        if need_logits:
            trace.logits = model.lm_head(batch.select(hidden, "answer")).float()
    return trace
