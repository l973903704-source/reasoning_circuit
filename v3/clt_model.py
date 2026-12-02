"""共享跨层转码器及 Qwen3 因果回放。提供原始模型、真实值回填和可移植的替换模型前向。"""

import hashlib
import math
from contextlib import ExitStack
from pathlib import Path

import torch
from torch import nn


def file_sha256(path):
    """分块计算文件指纹，供训练账本和留出复验检查 checkpoint 身份。"""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


class SharedCLT(nn.Module):
    """在同一 token 的多个源层编码，并沿全部合法跨层路径预测 MLP 输出。"""

    def __init__(self, hidden_size, layers=(7, 14, 21), features=2048, k=32):
        """按 Qwen 的隐藏维度创建每层的独立编码器、目标偏置和跨层解码矩阵。"""
        super().__init__()
        self.layers = tuple(layers)
        if not self.layers or self.layers != tuple(sorted(set(self.layers))) or min(self.layers) < 0:
            raise ValueError("layers 必须为非空、递增且不重复的零索引层号")
        if not 1 <= k <= features:
            raise ValueError("要求 1 <= k <= features")
        self.k = k
        self.features = features
        self.hidden_size = hidden_size
        self.encoders = nn.ModuleDict({str(s): nn.Linear(hidden_size, features) for s in layers})
        self.biases = nn.ParameterDict({str(t): nn.Parameter(torch.zeros(hidden_size)) for t in layers})
        self.decoders = nn.ModuleDict({
            f"{s}_{t}": nn.Linear(features, hidden_size, bias=False)
            for t in layers for s in layers if s <= t
        })

    def config(self):
        """导出重建同构 CLT 所需的构造配置。"""
        return dict(hidden_size=self.hidden_size, layers=list(self.layers), features=self.features, k=self.k)

    def encode(self, layer, values):
        """将一层的归一化前残差映射为 ReLU 后至多 K 个非零特征。"""
        encoder = self.encoders[str(layer)]
        dense = torch.relu(encoder(values.to(encoder.weight)))
        selected, indices = dense.topk(self.k, dim=-1)
        return torch.zeros_like(dense).scatter(-1, indices, selected)

    def decode(self, target, activations):
        """把当前及更早源层同位置的特征投射并加和，重建目标层 MLP 输出。"""
        result = self.biases[str(target)]
        for source in self.layers:
            if source <= target:
                result = result + self.decoders[f"{source}_{target}"](activations[source])
        return result

    def forward(self, inputs):
        """对一批同位置的原模型向量同时重建各目标层，供 CLT 梯度更新。"""
        activations = {s: self.encode(s, inputs[s]) for s in self.layers}
        return {t: self.decode(t, activations) for t in self.layers}


class CLTRunner:
    """在固定 Qwen3 的选定层读取激活或逐层替换 MLP，支持绝对 token 位置的单标量写入。"""

    def __init__(self, model, clt):
        """检查当前模型结构，并保存与记录的 hook 语义相对应的实际模块。"""
        self.model = model
        self.clt = clt
        if model.config.model_type != "qwen3":
            raise ValueError(f"要求 Qwen3 的 decoder 层结构，实际为 {model.config.model_type}")
        self.device = model.get_input_embeddings().weight.device
        self.blocks = {s: model.model.layers[s] for s in clt.layers}
        self.modules = {
            s: (block.post_attention_layernorm, block.mlp) for s, block in self.blocks.items()
        }
        names = {id(module): name for name, module in model.named_modules()}
        self.module_paths = {
            s: {"rmsnorm_input": names[id(norm)], "mlp_output": names[id(mlp)]}
            for s, (norm, mlp) in self.modules.items()
        }

    @torch.no_grad()
    def forward(self, ids, mode="replace", patch=None, use_cache=False, past_key_values=None,
                position_offset=0, capture=False, capture_positions=None, last_logits_only=False,
                encode_original=True):
        """回放一个无 padding 前缀或续段，返回 HF 输出及按层保存的 x、y、Top-K 激活。

        patch 是 (全局 token 位置、层、特征、值)。传入缓存时 offset 是续段首 token
        的绝对下标；已缓存的改动由 KV 携带。capture_positions 是续段内的局部下标。
        """
        if mode not in {"original", "replace", "refill"}:
            raise ValueError(f"未知回放模式 {mode}")
        tokens = torch.as_tensor(ids, device=self.device, dtype=torch.long).reshape(1, -1)
        if not tokens.shape[1] or position_offset < 0:
            raise ValueError("回放需要非空序列和非负 offset")
        if past_key_values is not None and position_offset != past_key_values.get_seq_length():
            raise ValueError("缓存长度与 position_offset 不一致")
        if past_key_values is None and position_offset:
            raise ValueError("无缓存回放的首个位置必须为零")
        if patch is not None:
            pos, src, feature, scalar = patch
            if mode != "replace" or src not in self.blocks or not 0 <= feature < self.clt.features:
                raise ValueError("patch 的模式、源层或特征编号无效")
            if not position_offset <= pos < position_offset + tokens.shape[1] or not math.isfinite(float(scalar)):
                raise ValueError("patch 不在本次回放段内，或写入值无效")

        snapshots = {"x": {}, "y": {}, "a": {}}
        current = {}
        indices = None
        if capture_positions is not None:
            indices = torch.as_tensor(capture_positions, device=self.device, dtype=torch.long)

        def select(tensor):
            """只保留请求的位置，以免将整段原模型激活常驻显存。"""
            return tensor if indices is None else tensor.index_select(1, indices)

        def input_hook(layer):
            """构造 RMSNorm 输入端 hook，并在替换路径上编码当前前向的实际残差。"""
            def on_input(module, args):
                """采集输入并在指定源层的 Top-K 结果上应用一次标量写入。"""
                x = args[0]
                if capture:
                    snapshots["x"][layer] = select(x).detach()
                if mode == "replace":
                    a = self.clt.encode(layer, x)
                    if patch is not None and layer == src:
                        a[0, pos - position_offset, feature] = float(scalar)
                    current[layer] = a
                    if capture:
                        snapshots["a"][layer] = select(a).detach()
                elif capture and encode_original:
                    snapshots["a"][layer] = self.clt.encode(layer, snapshots["x"][layer]).detach()
            return on_input

        def output_hook(layer):
            """构造 MLP 输出端 hook，按所选模式保留、原值回填或替换残差更新量。"""
            def on_output(module, args, original):
                """保存实际 MLP 输出，必要时将该输出替换为同一次前向的 CLT 跨层预测。"""
                if capture:
                    snapshots["y"][layer] = select(original).detach()
                if mode == "replace":
                    return self.clt.decode(layer, current).to(original)
                if mode == "refill":
                    return original.clone()
                return None
            return on_output

        with ExitStack() as hooks:
            if mode != "original" or capture:
                for layer, (norm, mlp) in self.modules.items():
                    hooks.callback(norm.register_forward_pre_hook(input_hook(layer)).remove)
                    hooks.callback(mlp.register_forward_hook(output_hook(layer)).remove)
            kwargs = {"logits_to_keep": 1} if last_logits_only else {}
            output = self.model(input_ids=tokens, past_key_values=past_key_values,
                                use_cache=use_cache, return_dict=True, **kwargs)
        return output, snapshots


def load_clt(run_dir, model):
    """加载训练产物和已冻结的 Qwen 模型，返回可用于行为验证与干预的替换运行器。"""
    checkpoint = torch.load(Path(run_dir) / "clt" / "checkpoint.pt", map_location="cpu", weights_only=True)
    clt = SharedCLT(**checkpoint["architecture"])
    clt.load_state_dict(checkpoint["state_dict"])
    clt.to(model.get_input_embeddings().weight.device).eval()
    model.eval()
    return CLTRunner(model, clt)
