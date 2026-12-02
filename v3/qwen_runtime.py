"""在集群固定 Qwen 快照、回放原始 token、按种子思考采样并严格解析最终整数。"""
import bisect
import fcntl
import re
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, __version__ as transformers_version
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

from storage import atomic_lines, fingerprint, read_json, rows, write_json


def download_snapshot(root, cfg):
    """下载一个确切的 HF revision；重启时复用该运行已登记的权重和 tokenizer。"""
    path = root / "config" / "model_snapshot.json"
    previous = read_json(path) if path.exists() else {}
    cache = root.parent / "model_cache"
    snapshot = Path(snapshot_download(
        cfg["model_id"], revision=previous.get("revision", cfg["revision"]), cache_dir=str(cache),
        allow_patterns=["*.safetensors", "*.json", "*.model", "*.txt", "*.jinja"],
    ))
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    record = {"model": cfg["model_id"], "revision": snapshot.name,
              "snapshot": str(snapshot.relative_to(root.parent)), "template": tokenizer.chat_template,
              "tokenizer": tokenizer.__class__.__name__, "template_sha256": fingerprint(tokenizer.chat_template),
              "transformers": transformers_version, "torch": str(torch.__version__)}
    if previous and previous != record:
        raise ValueError("当前环境或聊天模板与已登记的模型快照不符，请使用新的 run_id。")
    write_json(path, record)
    questions = root / "data/questions.jsonl"
    if questions.is_file():
        q = next(rows(questions))
        example = tokenizer.apply_chat_template([{"role":"user","content":q["prompt"]}],
                    tokenize=False, add_generation_prompt=True, enable_thinking=True)
        atomic_lines(root / "config/prompt.txt", [f"qid={q['qid']}\n", example])


class TokenText:
    """按 Qwen ByteLevel 词表还原每个原始 token 的字节区间，避免重新分词。"""

    def __init__(self, tokenizer, ids):
        """建立字符到原始 token 的边界映射，并逐字节核对 tokenizer 解码。"""
        self.text = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        byte_map = {letter: value for value, letter in bytes_to_unicode().items()}
        added = set(tokenizer.added_tokens_decoder)
        pieces = []
        self.ends = [0]
        for token_id, token in zip(ids, tokenizer.convert_ids_to_tokens(ids)):
            piece = token.encode("utf-8") if token_id in added else bytes(byte_map[c] for c in token)
            pieces.append(piece)
            self.ends.append(self.ends[-1] + len(piece))
        self.lossless = b"".join(pieces) == self.text.encode("utf-8")

    def boundary(self, char_index, side):
        """把字符边界映射到 token；步骤结束向上取整，下一步/披露起点向下取整。"""
        if not self.lossless or not 0 <= char_index <= len(self.text):
            raise ValueError("原始字节无法无损映射到字符边界")
        offset = len(self.text[:char_index].encode("utf-8"))
        if side == "end":
            return bisect.bisect_left(self.ends, offset)
        return bisect.bisect_right(self.ends, offset) - 1


class QwenRuntime:
    """为自然生成、CLT 干预与 CPU 评审提供一致的模板、分词器和采样实现。"""

    def __init__(self, root, cfg, with_model=True):
        """加载该运行登记的本地快照；仅计算 logits 的阶段才加载 GPU 模型。"""
        self.cfg = cfg
        self.snapshot = read_json(root / "config/model_snapshot.json")
        path = root.parent / self.snapshot["snapshot"]
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
        self.close_think = self.tokenizer.convert_tokens_to_ids("</think>")
        if self.tokenizer.convert_ids_to_tokens(self.close_think) != "</think>":
            raise ValueError("快照缺少 Qwen3 的思考结束标记。")
        self.model = None
        if with_model:
            if not torch.cuda.is_available():
                raise RuntimeError("此阶段需要 Slurm GPU 节点。")
            precision_path = root / "config/inference.json"
            with (root / "config/inference.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not precision_path.exists():
                    write_json(precision_path, {
                        "dtype":"bfloat16" if torch.cuda.is_bf16_supported() else "float32",
                        "first_gpu":torch.cuda.get_device_name(), "cuda":torch.version.cuda,
                        "torch":str(torch.__version__), "transformers":transformers_version,
                        "attention":"sdpa", "model_revision":self.snapshot["revision"]})
                precision = read_json(precision_path)
            if precision["torch"] != str(torch.__version__) or precision["transformers"] != transformers_version:
                raise RuntimeError("节点的软件版本与本次运行的首个采样作业不一致。")
            dtype = {"bfloat16":torch.bfloat16,"float32":torch.float32}[precision["dtype"]]
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                raise RuntimeError("本次运行已固定 BF16，请将此作业提交到支持 BF16 的同类 GPU。")
            self.model = AutoModelForCausalLM.from_pretrained(
                path, torch_dtype=dtype, local_files_only=True, attn_implementation="sdpa"
            ).to("cuda").eval().requires_grad_(False)
            eos = self.model.generation_config.eos_token_id
            stops = [eos] if isinstance(eos, int) else list(eos or [])
            self.stop_ids = set(stops + [self.tokenizer.eos_token_id])

    def prompt(self, question):
        """用快照自带的 thinking 模板构造只包含英文题面的模型输入。"""
        return self.tokenizer.apply_chat_template(
            [{"role": "user", "content": question}], tokenize=True,
            add_generation_prompt=True, enable_thinking=True,
        )

    def decode(self, ids):
        """按原样解码，包括思考分隔符、空白和特殊 token。"""
        return self.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)

    def final_answer(self, prompt_ids, generated_ids, finish_reason):
        """从末个思考结束标记后的完整回答解析整数，兼容直接输出完整整数的作答。"""
        base = len(prompt_ids)
        ids = list(generated_ids)
        missing = {"answer": None, "answer_start": None, "valid_end": base,
                   "status": "truncated" if finish_reason == "length" else "missing_answer"}
        start = len(ids) - ids[::-1].index(self.close_think) if self.close_think in ids else 0
        end = len(ids)
        terminators = {self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|endoftext|>")}
        if end > start and ids[-1] in terminators:
            end -= 1
        if start == 0 and self.tokenizer.convert_tokens_to_ids("<think>") in ids[:end]:
            missing["valid_end"] = base + end
            return missing
        final = TokenText(self.tokenizer, ids[start:end])
        # 即使输出截断或格式异常，仍可确定思考区是有效训练前缀。
        missing["valid_end"] = base + start
        match = re.fullmatch(r"\s*([+-]?[0-9]+)\s*", final.text, flags=re.ASCII)
        if finish_reason == "length" or not match or not final.lossless:
            if finish_reason != "length" and final.text.strip():
                missing["status"] = "invalid_format"
            return missing
        answer_start = base + start + final.boundary(match.start(1), "start")
        return {"answer": int(match.group(1)), "answer_start": answer_start,
                "valid_end": answer_start, "status": "ok"}

    @torch.inference_mode()
    def sample(self, prefix_ids, seed, runner=None, patch=None):
        """以一次前缀前向建立独立 KV 缓存，随后逐 token 采样并保留原始输出。"""
        settings = self.cfg["generation"]
        device = self.model.device
        generator = torch.Generator(device=device).manual_seed(seed)
        token_input = torch.as_tensor([prefix_ids], device=device)
        cache = None
        position = 0
        output = []
        reason = "length"
        for index in range(settings["max_new_tokens"]):
            if runner is None:
                result = self.model(input_ids=token_input, past_key_values=cache,
                                    use_cache=True, logits_to_keep=1)
            else:
                result, _ = runner.forward(token_input, patch=patch if index == 0 else None,
                                           use_cache=True, past_key_values=cache, position_offset=position,
                                           last_logits_only=True)
            cache = result.past_key_values
            scores = result.logits[0, -1].float() / settings["temperature"]
            scores[len(self.tokenizer):] = -torch.inf
            k = settings["top_k"]
            if k > 0:
                scores.masked_fill_(scores < scores.topk(min(k, scores.numel())).values[-1], -torch.inf)
            # 在保留项上做 nucleus 采样，紧凑排序减少逐 token 的全词表排序成本。
            finite = torch.where(torch.isfinite(scores))[0]
            values, order = scores[finite].sort(descending=True)
            probs = values.softmax(dim=0)
            keep = (probs.cumsum(0) - probs) < settings["top_p"]
            keep &= probs >= probs[0] * settings["min_p"]
            sampled = torch.multinomial(probs * keep, 1, generator=generator)
            next_id = finite[order[sampled]].item()
            output.append(next_id)
            if next_id in self.stop_ids:
                reason = "eos"
                break
            position += token_input.shape[1]
            token_input = torch.as_tensor([[next_id]], device=device)
        return {"generated_ids": output, "finish_reason": reason, "text": self.decode(output)}
