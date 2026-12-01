"""构造 100 个独立系数组合，教师生成草稿，按完整目标提示验证 token 对齐。"""
import argparse
import itertools
import json
import random
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from common import digest, dump, frozen_model, jsonl, model_ref, read, tokenizer


COUNTS = {"simple": (10, 5, 5), "nested": (30, 35, 15)}
SPLITS = ("train", "explore", "test")
CONDITIONS = ("bare", "correct", "wrong")
ANSWER_PREFIX = "Answer: "


def check_digit_boundary(tok, prompt, ids, digit_ids):
    """数字读出点是助手前缀末尾的空格；验证后续每个答案恰占一个 token。"""
    for n, digit_id in enumerate(digit_ids):
        if tok.encode(prompt + str(n), add_special_tokens=False) != ids + [digit_id]:
            raise ValueError(f"Digit {n} is not a single continuation at the answer boundary")


def combine(left, right, op):
    sign = 1 if op == "+" else -1
    return tuple(a + sign * b for a, b in zip(left, right, strict=True))


def expressions(coef, constants, op):
    # 每个多项式节点同时保存 x 的系数和常数项。
    leaves = list(zip(coef, constants, strict=True))
    terms = [f"({a}x + {b})" for a, b in leaves]
    middle = combine(leaves[-2], leaves[-1], op)
    states = {"leaves": leaves}
    if len(coef) == 3:
        states["inner"] = middle
        states["root"] = combine(leaves[0], middle, "-")
        expr = f"{terms[0]} - ({terms[1]} {op} {terms[2]})"
        formula = f"{coef[0]} - ({coef[1]} {op} {coef[2]})"
    else:
        states["root"] = middle
        expr = f"{terms[0]} {op} {terms[1]}"
        formula = f"{coef[0]} {op} {coef[1]}"
    return expr, formula, states


def group_specs(seed):
    rng = random.Random(seed)
    for size, template in ((2, "simple"), (3, "nested")):
        eligible = []
        for coef in itertools.product(range(1, 10), repeat=size):
            values = [expressions(coef, (0,) * size, op)[2]["root"][0] for op in "-+"]
            if min(values) >= 0 and max(values) <= 9 and values[0] != values[1]:
                eligible.append(coef)
        rng.shuffle(eligible)
        offset = 0
        constants = list(itertools.product(range(1, 10), repeat=size))
        for split, count in zip(SPLITS, COUNTS[template], strict=True):
            subset = eligible[offset:offset + count]
            if len(subset) != count:
                raise ValueError("Insufficient independent groups")
            offset += count
            for coef in subset:
                group = template + "_" + "_".join(map(str, coef))
                for replica, const in enumerate(rng.sample(constants, 4)):
                    yield dict(group=group, mirror=f"{group}_{replica}", template=template,
                               split=split, coefficients=coef, constants=const)


@torch.inference_mode()
def teacher_draft(model, tok, expr, formula, coef):
    """先让 3B 自由解码；格式不合格时，仍由 3B 在已验证的续写中逐 token 生成。"""
    digits = ", ".join(map(str, coef))
    choices = [
        f"Step 1. {intro} {digits}.\nStep 2. {action} {formula}."
        for intro in ("The coefficients in order are", "The coefficients of x are")
        for action in ("Combine them as", "The coefficient expression is")
    ]
    msg = (f"Write exactly two lines for the coefficient of x in {expr}. "
           "In step 1 list the coefficients in order. In step 2 write the unevaluated expression. "
           "Use this exact two-line format, with no commentary or final answer:\n" + choices[0])
    inputs = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=True,
                                     add_generation_prompt=True, return_tensors="pt").to(model.device)
    generation = dict(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                      do_sample=False, num_beams=1, eos_token_id=tok.eos_token_id,
                      pad_token_id=tok.eos_token_id)
    free = model.generate(**generation, max_new_tokens=96)
    response = tok.decode(free[0, inputs.shape[1]:], skip_special_tokens=True,
                          clean_up_tokenization_spaces=False).strip()
    if response in choices:
        return {"draft": response, "method": "validated_greedy"}

    # 避免无关说明或提前透露数值。回退路径仍调用同一教师，不用程序冒充教师输出。
    trie = {}
    lengths = []
    for text in choices:
        ids = tok.encode(text, add_special_tokens=False)
        lengths.append(len(ids))
        node = trie
        for token in ids:
            node = node.setdefault(token, {})
        node[tok.eos_token_id] = {}
    def allowed(batch_id, sequence):
        node = trie
        for token in sequence[inputs.shape[1]:].tolist():
            node = node[token]
        return list(node)
    out = model.generate(**generation, prefix_allowed_tokens_fn=allowed,
                         max_new_tokens=max(lengths) + 1)
    result = tok.decode(out[0, inputs.shape[1]:], skip_special_tokens=True,
                        clean_up_tokenization_spaces=False)
    if result not in choices:
        raise ValueError(f"Unverified teacher completion: {result!r}")
    return {"draft": result, "method": "validated_constrained", "first_attempt": response}


def token_at(offsets, char):
    return next(i for i, (start, end) in enumerate(offsets) if start <= char < end)


def make_rows(spec, draft_a, tok, digit_ids):
    coef, const = spec["coefficients"], spec["constants"]
    sides = {op: expressions(coef, const, op) for op in "-+"}
    formula_a = sides["-"][1]
    if not draft_a.endswith(formula_a + "."):
        raise ValueError("Cached draft formula differs from the exact coefficient expression")
    prefix = draft_a[:-len(formula_a) - 1]
    records = []
    for branch, op, other in (("A", "-", "+"), ("B", "+", "-")):
        expression, _, states = sides[op]
        g, w = states["root"][0], sides[other][2]["root"][0]
        question = f"What is the coefficient of x in {expression}?"
        trio = []
        for condition in CONDITIONS:
            draft_op = other if condition == "wrong" else op
            formula = sides[draft_op][1]
            draft = "" if condition == "bare" else prefix + formula + "."
            content = question + ("\n\nDraft:\n" + draft if draft else "")
            messages = [{"role": "system", "content": "Answer the question with a single digit."},
                        {"role": "user", "content": content}]
            prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True) + ANSWER_PREFIX
            encoded = tok(prompt, add_special_tokens=False, return_offsets_mapping=True)
            ids = encoded["input_ids"]
            check_digit_boundary(tok, prompt, ids, digit_ids)
            pos = {"answer": len(ids) - 1}
            if draft:
                start = prompt.rindex(formula)
                edit_char = start + formula.rindex(draft_op)
                operand_char = start + formula.rindex(str(coef[-1]))
                pos["operator"] = token_at(encoded["offset_mapping"], edit_char)
                pos["operand"] = token_at(encoded["offset_mapping"], operand_char)
            qid = spec["mirror"] + branch
            trio.append(dict(spec, id=qid + "_" + condition, qid=qid, branch=branch, condition=condition,
                             question=question, draft=draft, prompt=prompt, ids=ids, positions=pos,
                             g=g, w=w, draft_answer=(w if condition == "wrong" else g) if draft else None,
                             gold_states=states, first_error_step=2 if condition == "wrong" else None,
                             edit=[op, other] if condition == "wrong" else None))
        clean, wrong = trio[1:]
        diffs = [i for i, (x, y) in enumerate(zip(clean["ids"], wrong["ids"], strict=True)) if x != y]
        if diffs != [clean["positions"]["operator"]] or clean["positions"] != wrong["positions"]:
            raise ValueError(f"Unaligned edit for {qid}")
        records.extend(trio)
    return records


def generate(cfg, root, out):
    cache = root / "teacher_cache"
    cache.mkdir(exist_ok=True)
    ref_file = cache / "models.json"
    if not ref_file.exists():
        dump(ref_file, {key: model_ref(cfg[key], cfg[key + "_revision"]) for key in ("teacher", "target")})
    refs = read(ref_file)
    tok = tokenizer(refs["target"])
    teacher_tok = tokenizer(refs["teacher"])
    teacher = frozen_model(refs["teacher"])
    digit_ids = [tok.encode(str(n), add_special_tokens=False) for n in range(10)]
    if any(len(ids) != 1 for ids in digit_ids) or len(set(x[0] for x in digit_ids)) != 10:
        raise ValueError("Ten distinct digit tokens are required")
    digit_ids = [x[0] for x in digit_ids]
    rows = []
    methods = Counter()
    for i, spec in enumerate(group_specs(cfg["seed"]), 1):
        path = cache / (spec["mirror"] + ".json")
        if not path.exists():
            expr, formula, _ = expressions(spec["coefficients"], spec["constants"], "-")
            dump(path, teacher_draft(teacher, teacher_tok, expr, formula, spec["coefficients"]))
        accepted = read(path)
        methods[accepted["method"]] += 1
        rows.extend(make_rows(spec, accepted["draft"], tok, digit_ids))
        if i % 25 == 0:
            print(f"Validated {i}/400 mirror groups", flush=True)
    counts = Counter(r["split"] for r in rows)
    if counts != {"train": 960, "explore": 960, "test": 480} or len({r["id"] for r in rows}) != 2400:
        raise ValueError(f"Unexpected data counts {counts}")
    groups = {split: sorted({r["group"] for r in rows if r["split"] == split}) for split in SPLITS}
    group_sets = [set(groups[s]) for s in SPLITS]
    if ([len(s) for s in group_sets] != [40, 40, 20]
            or len(set.union(*group_sets)) != 100):
        raise ValueError("Group overlap or incomplete split")
    for split in SPLITS:
        jsonl(out / f"{split}.jsonl", (r for r in rows if r["split"] == split))
    dump(out / "manifest.json", dict(models=refs, digit_ids=digit_ids, counts=counts, groups=groups,
                                      seed=cfg["seed"], conditions=CONDITIONS, teacher_methods=methods,
                                      answer_prefix=ANSWER_PREFIX))


def prepare_space_run(source):
    """复用已生成的数据，单独建立空格读出版本。仅用 tokenizer，在集群 CPU 上运行。"""
    source = source.resolve()
    target = source.with_name(source.name + "_space")
    original = source / "generate"
    manifest_path = original / "manifest.json"
    manifest = read(manifest_path)
    origin_hash = digest(manifest_path)
    if not (original / "complete.json").is_file():
        raise ValueError("Source generation is incomplete")
    if target.exists():
        existing = read(target / "generate" / "manifest.json")
        if (existing.get("source_manifest_sha256") == origin_hash
                and existing.get("answer_prefix") == ANSWER_PREFIX
                and (target / "generate" / "complete.json").is_file()):
            print(f"Prepared run already exists: {target}")
            return
        raise FileExistsError(target)
    tok = tokenizer(manifest["models"]["target"])
    space_ids = tok.encode(" ", add_special_tokens=False)
    if len(space_ids) != 1:
        raise ValueError("Expected one standalone space token for this tokenizer")

    # 只发布完整目录，避免后续阶段读到半写入的 JSONL。旧运行不做任何写入。
    with TemporaryDirectory(dir=source.parent, prefix=".prepare_space_") as tmp:
        prepared = Path(tmp) / "run"
        out = prepared / "generate"
        out.mkdir(parents=True)
        dump(prepared / "config.json", read(source / "config.json"))
        for split in SPLITS:
            filename = split + ".jsonl"
            path = original / filename
            if digest(path) != manifest["sha256"][split]:
                raise ValueError(f"Source checksum mismatch: {path}")
            with path.open(encoding="utf-8") as stream:
                rows = [json.loads(line) for line in stream]
            if len(rows) != manifest["counts"][split]:
                raise ValueError(f"Source count mismatch: {split}")
            for row in rows:
                if not row["prompt"].endswith("Answer:") or row["positions"]["answer"] != len(row["ids"]) - 1:
                    raise ValueError(f"Unexpected original boundary: {row['id']}")
                prompt = row["prompt"] + " "
                ids = tok.encode(prompt, add_special_tokens=False)
                if ids != row["ids"] + space_ids:
                    raise ValueError(f"Earlier tokens changed: {row['id']}")
                check_digit_boundary(tok, prompt, ids, manifest["digit_ids"])
                row.update(prompt=prompt, ids=ids)
                row["positions"]["answer"] = len(ids) - 1
            jsonl(out / filename, rows)
            manifest["sha256"][split] = digest(out / filename)
        manifest.update(answer_prefix=ANSWER_PREFIX, source_manifest_sha256=origin_hash)
        dump(out / "manifest.json", manifest)
        dump(out / "complete.json", {"stage":"generate", "method":"reuse_add_one_space",
                                     "source_run":source.name, "space_token_id":space_ids[0]})
        prepared.rename(target)
    print(f"Prepared {target} | splits {manifest['counts']}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare a space-prefilled run from existing v2 data")
    parser.add_argument("--space-from", required=True, type=Path)
    prepare_space_run(parser.parse_args().space_from)
