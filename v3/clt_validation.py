"""在集群检查 Qwen/CLT 前向与缓存，并按语义位置统计未修改模型上的重建误差。"""
from pathlib import Path

import torch

from clt_model import file_sha256, load_clt
from clt_training import POSITION_TYPES, corpus, position_indices, valid_length
from storage import fingerprint, read_json, write_json


def compare(left, right, atol, rtol):
    """比较同形张量的逐元素误差，记录容差、最大绝对差与通过状态。"""
    a, b = left.float(), right.float()
    delta = (a - b).abs()
    finite = bool(torch.isfinite(delta).all())
    return {"passed": finite and bool((delta <= atol + rtol * b.abs()).all()),
            "atol": atol, "rtol": rtol, "max_abs_error": delta.max().item() if finite else None}


@torch.inference_mode()
def numerical_checks(root, runner, records, labels, options, checkpoint):
    """核对真实输出回填、Top-K、路径、权重重载、原值移植和带单点改动的缓存续写。"""
    dtype = runner.model.dtype
    cache_atol = options.get("cache_atol", 0.25 if dtype == torch.bfloat16 else 0.0005)
    cache_rtol = options.get("cache_rtol", 0.01 if dtype == torch.bfloat16 else 0.0001)
    equal_atol = options.get("refill_atol", 0.0001)
    case_limit = int(options.get("numeric_prefix_count", 3))
    if case_limit < 1:
        raise ValueError("数值检查需要至少一个前缀")
    probe = checkpoint["reload_probe"]
    predicted = runner.clt({s: x.to(runner.device) for s, x in probe["input"].items()})
    checks = [{"name": "checkpoint_reload", "layer": s,
               **compare(v.cpu(), probe["expected"][s], equal_atol, 0)} for s, v in predicted.items()]
    paths = sorted(runner.clt.decoders.keys())
    expected = sorted(f"{s}_{t}" for s in runner.clt.layers for t in runner.clt.layers if s <= t)
    checks.append({"name": "decoder_paths", "actual": paths, "expected": expected, "passed": paths == expected})
    n_cases = 0
    seen_questions = set()
    for tid in sorted(records):
        row = records[tid]
        length = min(valid_length(row, labels[tid]), 128)
        if length < 2 or row["qid"] in seen_questions:
            continue
        seen_questions.add(row["qid"])
        ids = (row["prompt_ids"] + row["generated_ids"])[:length]
        prefix, extra = ids[:-1], ids[-1:]
        case = {"trajectory_id": tid, "prefix_length": len(prefix)}
        original, _ = runner.forward(prefix, mode="original", last_logits_only=True)
        refill, _ = runner.forward(prefix, mode="refill", last_logits_only=True)
        checks.append({**case, "name": "true_mlp_refill",
                       **compare(refill.logits, original.logits, equal_atol, 0)})
        base, snapshots = runner.forward(prefix, capture=True, last_logits_only=True)
        for source, a in snapshots["a"].items():
            nnz = int(a.count_nonzero(dim=-1).max())
            checks.append({**case, "name": "local_sparsity", "layer": source,
                           "max_nonzero": nnz, "passed": nnz <= runner.clt.k})
        # 轮换源层，检查各类跨层解码路径上的实际单点写入。
        source = runner.clt.layers[n_cases % len(runner.clt.layers)]
        values = snapshots["a"][source][0, -1]
        j = int(values.argmax())
        scalar = float(values[j])
        index = len(prefix) - 1
        same = (index, source, j, scalar)
        filled, _ = runner.forward(prefix, patch=same, last_logits_only=True)
        checks.append({**case, "name": "self_fill", "layer": source, "feature": j,
                       **compare(filled.logits, base.logits, equal_atol, 0)})
        changed = (index, source, j, scalar + max(1.0, abs(scalar) * 0.1))
        cached, written = runner.forward(prefix, patch=changed, use_cache=True, last_logits_only=True,
                                         capture=True, capture_positions=[index])
        actual = written["a"][source][0, 0, j]
        expected_scalar = actual.new_tensor(changed[3])
        checks.append({**case, "name": "single_position_write", "patch": changed,
                       **compare(actual, expected_scalar, 0, 0)})
        plain, _ = runner.forward(prefix, patch=changed, last_logits_only=True)
        checks.append({**case, "name": "patched_prefill_cache", "patch": changed,
                       **compare(cached.logits, plain.logits, cache_atol, cache_rtol)})
        after, _ = runner.forward(extra, past_key_values=cached.past_key_values, position_offset=len(prefix),
                                  use_cache=True, last_logits_only=True)
        full, _ = runner.forward(ids, patch=changed, last_logits_only=True)
        checks.append({**case, "name": "patched_cache_after_next_token", "appended_id": extra[0],
                       "patch": changed, **compare(after.logits, full.logits, cache_atol, cache_rtol)})
        n_cases += 1
        if n_cases == case_limit:
            break
    return {"dtype": str(dtype), "n_prefixes": n_cases, "hook_paths": runner.module_paths,
            "passed": bool(n_cases) and all(check["passed"] for check in checks), "checks": checks}


@torch.inference_mode()
def reconstruct_one(runner, row, label, anchors, means, radius):
    """在一条未修改的自然轨迹上计算四类位置的误差和非零数之和。"""
    end = valid_length(row, label)
    groups = position_indices(range(end), label, anchors, radius)
    if not end:
        return {}
    seq = (row["prompt_ids"] + row["generated_ids"])[:end]
    _, snapshot = runner.forward(seq, mode="original", capture=True, last_logits_only=True)
    cells = {}
    for s in runner.clt.layers:
        truth = snapshot["y"][s][0].float()
        reconstruction = runner.clt.decode(s, snapshot["a"])[0]
        mse = (truth - reconstruction).square().mean(-1)
        nnz = snapshot["a"][s][0].count_nonzero(dim=-1)
        for name, idx in groups.items():
            if not idx:
                continue
            where = slice(None) if name == "all_valid" else idx
            baseline = means[name].get(s)
            base_sum = None
            if baseline is not None:
                base_sum = float((truth[where] - baseline).square().mean(-1).double().sum())
            cells[f"{s}/{name}"] = {"n": len(idx), "squared_error_per_dim_sum": float(mse[where].double().sum()),
                                      "nonzero_sum": int(nnz[where].sum()), "baseline_error_per_dim_sum": base_sum}
    return cells


def validate_clt(root, cfg, runtime, split):
    """固定训练 checkpoint，在探索或留出划分执行数值检查并输出可续跑的分层重建报告。"""
    if split not in {"explore", "test"}:
        raise ValueError("验证阶段仅允许 explore 或 test")
    root = Path(root)
    folder = root / ("validation" if split == "explore" else "heldout")
    checkpoint_path = root / "clt/checkpoint.pt"
    checkpoint_sha = file_sha256(checkpoint_path)
    if checkpoint_sha != read_json(root / "clt/training.json")["checkpoint_sha256"]:
        raise ValueError("训练报告与 checkpoint 指纹不一致")
    runner = load_clt(root, runtime.model)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    records, labels, anchors = corpus(root, split)
    options = cfg.get("clt", {})
    radius = options.get("first_error_radius", 3)
    numerics = numerical_checks(root, runner, records, labels, options, checkpoint)
    numerics.update(split=split, checkpoint_sha256=checkpoint_sha)
    write_json(folder / "numerics.json", numerics)
    if not numerics["passed"]:
        raise RuntimeError(f"CLT 数值核验未通过，详见 {folder / 'numerics.json'}")
    means = {name: {s: v.to(runner.device) for s, v in vectors.items()}
             for name, vectors in checkpoint["mean_vectors"].items()}
    train_counts = checkpoint["mean_position_counts"]
    del checkpoint
    totals = {f"{s}/{name}": dict(n=0, mse=0., nonzero=0, baseline=0., trajectories=0)
              for s in runner.clt.layers for name in POSITION_TYPES}
    for tid in sorted(records):
        row = records[tid]
        label = labels[tid]
        key = fingerprint([checkpoint_sha, row["prompt_ids"], row["generated_ids"], label, sorted(anchors[tid]), radius])
        path = folder / "reconstruction_by_trajectory" / f"{tid}.json"
        saved = read_json(path) if path.exists() else {}
        if saved.get("input_hash") != key:
            saved = {"input_hash": key, "trajectory_id": tid,
                     "cells": reconstruct_one(runner, row, label, anchors[tid], means, radius)}
            write_json(path, saved)
        for cell, value in saved["cells"].items():
            acc = totals[cell]
            acc["n"] += value["n"]
            acc["mse"] += value["squared_error_per_dim_sum"]
            acc["nonzero"] += value["nonzero_sum"]
            acc["baseline"] += value["baseline_error_per_dim_sum"] or 0
            acc["trajectories"] += 1
    cells = []
    for cell, value in totals.items():
        layer, name = cell.split("/")
        n = value["n"]
        cells.append({"layer": int(layer), "position_type": name, "positions": n,
                      "trajectories": value["trajectories"], "training_mean_positions": train_counts[name],
                      "clt_mse": value["mse"] / n if n else None,
                      "training_mean_mse": value["baseline"] / n if n and train_counts[name] else None,
                      "mean_nonzero": value["nonzero"] / n if n else None})
    report = {"split": split, "checkpoint_sha256": checkpoint_sha, "trajectory_count": len(records),
              "first_error_window": {"radius": radius, "inclusive": True, "unit": "original_token"},
              "cells": cells}
    write_json(folder / "reconstruction.json", report)
    return report
