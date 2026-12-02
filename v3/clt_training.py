"""从训练组自然 CoT 的有效前缀采样，回放原 Qwen，拟合共享 CLT 并保存可追溯的训练产物。"""

import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import torch

from clt_model import CLTRunner, SharedCLT, file_sha256


POSITION_TYPES = ("all_valid", "first_error_window", "next_step_anchor", "before_final_answer")


def read_rows(path):
    """读取流水线生成的 JSONL 记录，每行保持原有字段和 token 序列。"""
    with Path(path).open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def write_json(path, obj):
    """在目标目录原子写入 JSON 报告，防止集群作业中断后误读半个文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    draft = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with draft.open("w", encoding="utf-8") as stream:
            json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        os.replace(draft, path)
    finally:
        draft.unlink(missing_ok=True)


def save_tensor_file(path, payload):
    """原子写入权重或训练恢复点，保留中断前最近一次完整状态。"""
    draft = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, draft)
        os.replace(draft, path)
    finally:
        draft.unlink(missing_ok=True)


def corpus(root, split):
    """关联指定划分的原始 token、标注与配对中的下一步锚点，并校验记录唯一性。"""
    raw_path = root / "generation" / f"{split}_raw.jsonl"
    label_path = root / "labels" / f"{split}_trajectories.jsonl"
    pair_path = root / "pairs" / f"{split}_pairs.jsonl"
    raw = read_rows(raw_path)
    labels = read_rows(label_path)
    records = {row["trajectory_id"]: row for row in raw}
    annotations = {row["trajectory_id"]: row for row in labels}
    if len(raw) != len(records) or len(labels) != len(annotations) or records.keys() != annotations.keys():
        raise ValueError(f"{split} 轨迹和标签的 ID 必须唯一且完整对应")
    if any(record["split"] != split for record in raw):
        raise ValueError(f"{split} 轨迹文件中出现其他划分的数据")
    for tid, record in records.items():
        label = annotations[tid]
        if any(record[key] != label[key] for key in ("qid", "group_id", "valid_end", "answer_start")):
            raise ValueError(f"{tid} 的题组或已确认有效前缀与原始生成记录不符")
    anchors = defaultdict(set)
    if pair_path.is_file():
        for pair in read_rows(pair_path):
            for side in ("R", "D", "control"):
                prefix = pair.get(side)
                if prefix and prefix.get("patch_pos") is not None:
                    tid = prefix["trajectory_id"]
                    row = records[tid]
                    pos = prefix["patch_pos"]
                    if row["qid"] != pair["qid"] or not len(row["prompt_ids"]) <= pos < valid_length(row, annotations[tid]):
                        raise ValueError(f"{tid} 的下一步锚点不属于该题有效的生成前缀")
                    anchors[tid].add(pos)
    return records, annotations, anchors


def valid_length(row, annotation):
    """返回训练/重建可使用的独占末端，截断或异常轨迹仅使用已确认的前缀。"""
    end = annotation["valid_end"]
    n_tokens = len(row["prompt_ids"]) + len(row["generated_ids"])
    if not isinstance(end, int) or not 0 <= end <= n_tokens:
        raise ValueError(f"{row['trajectory_id']} 有效前缀长度越界: {end}")
    final_start = annotation.get("answer_start")
    if final_start is not None and not len(row["prompt_ids"]) <= final_start <= n_tokens:
        raise ValueError(f"{row['trajectory_id']} 最终答案边界越界")
    return min(end, final_start) if final_start is not None else end


def position_indices(positions, annotation, anchors, radius):
    """将局部样本索引按首错窗口、下一步锚点和最终回答前划分，允许语义类别交叠。"""
    first = annotation.get("first_error_pos")
    if annotation["category"] == "unobservable":
        first = None
    answer = annotation.get("answer_start")
    return {
        "all_valid": range(len(positions)),
        "first_error_window": [i for i, t in enumerate(positions) if first is not None and abs(t - first) <= radius],
        "next_step_anchor": [i for i, t in enumerate(positions) if t in anchors],
        "before_final_answer": [i for i, t in enumerate(positions) if answer is not None and t == answer - 1],
    }


def sample_plan(records, annotations, budget, limit, seed):
    """逐轮等概率遍历原题，在题内轮换打乱的轨迹，再均匀无放回抽本次监督位置。"""
    rng = random.Random(seed)
    by_question = defaultdict(list)
    for tid, row in records.items():
        if valid_length(row, annotations[tid]):
            by_question[row["qid"]].append(tid)
    if not by_question or min(budget, limit) <= 0:
        raise ValueError("训练组需要非空有效位置，且 token_budget、positions_per_trajectory 必须为正")
    queues = defaultdict(list)
    remaining = budget
    visits = []
    while remaining:
        questions = sorted(by_question)
        rng.shuffle(questions)
        for qid in questions:
            if not queues[qid]:
                queues[qid] = sorted(by_question[qid])
                rng.shuffle(queues[qid])
            tid = queues[qid].pop()
            end = valid_length(records[tid], annotations[tid])
            count = min(remaining, limit, end)
            positions = sorted(rng.sample(range(end), count))
            visits.append({"qid": qid, "trajectory_id": tid, "group_id": records[tid]["group_id"],
                           "valid_end": end, "positions": positions})
            remaining -= count
            if not remaining:
                break
    return visits


def train_clt(root, cfg, runtime):
    """冻结 Qwen 并按监督位置预算训练三层 CLT，保存训练均值、损失、采样账本与 checkpoint。"""
    root = Path(root)
    out = root / "clt"
    out.mkdir(parents=True, exist_ok=True)
    options = cfg.get("clt", {})
    seed = int(cfg["seed"])
    budget = int(options.get("token_budget", 250000))
    limit = int(options.get("positions_per_trajectory", 256))
    batch_size = int(options.get("batch_size", 256))
    radius = int(options.get("first_error_radius", 3))
    interval = int(options.get("checkpoint_interval", 50))
    if batch_size < 1 or radius < 0 or interval < 1:
        raise ValueError("CLT 批大小和保存间隔须为正，首错窗口半径须非负")
    train_paths = [root / "generation/train_raw.jsonl", root / "labels/train_trajectories.jsonl"]
    if (root / "pairs/train_pairs.jsonl").exists():
        train_paths.append(root / "pairs/train_pairs.jsonl")
    records, labels, anchors = corpus(root, "train")
    visits = sample_plan(records, labels, budget, limit, seed)
    torch.manual_seed(seed)
    model = runtime.model.eval().requires_grad_(False)
    device = model.get_input_embeddings().weight.device
    clt = SharedCLT(model.config.hidden_size, options.get("layers", [7, 14, 21]),
                    options.get("features", 2048), options.get("k", 32)).to(device)
    runner = CLTRunner(model, clt)
    optimizer = torch.optim.AdamW(clt.parameters(), lr=options.get("learning_rate", 0.0003),
                                  weight_decay=options.get("weight_decay", 0.01))
    inputs = {str(path.relative_to(root)): file_sha256(path) for path in train_paths}
    config = {
        "split": "train", "architecture": clt.config(), "model_id": runtime.snapshot["model"],
        "revision": runtime.snapshot["revision"], "model_dtype": str(model.dtype),
        "training_dtype": str(next(clt.parameters()).dtype), "hook_modules": runner.module_paths,
        "seed": seed, "options": options, "inputs_sha256": inputs, "torch_version": str(torch.__version__),
        "sampling": "shuffle_qids_each_round_then_cycle_trajectories_then_uniform_positions_without_replacement",
        "first_error_radius": radius, "indexing": "zero_based_prompt_plus_generated_ids",
    }
    fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    checkpoint_path = out / "checkpoint.pt"
    report_path = out / "training.json"
    if report_path.exists() and checkpoint_path.exists():
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report["input_fingerprint"] == fingerprint and file_sha256(checkpoint_path) == report["checkpoint_sha256"]:
            return
        raise ValueError("已有 CLT 的标注、配置或指纹与本次不同，请使用新的运行目录")
    write_json(out / "capture_config.json", config)
    write_json(out / "token_sampling.json", {"seed": seed, "positions_per_replay_limit": limit, "visits": visits})
    unique_positions = defaultdict(set)
    counts = Counter()
    for visit in visits:
        tid = visit["trajectory_id"]
        unique_positions[tid].update(visit["positions"])
        counts[labels[tid]["category"]] += len(visit["positions"])
    manifest = {
        "input_fingerprint": fingerprint, "input_sha256": inputs, "split": "train",
        "sampling_file": "clt/token_sampling.json", "sampling_sha256": file_sha256(out / "token_sampling.json"),
        "trajectory_ids": sorted(unique_positions), "unique_trajectories": len(unique_positions),
        "unique_questions": len({v["qid"] for v in visits}), "unique_groups": len({v["group_id"] for v in visits}),
        "unique_positions": sum(map(len, unique_positions.values())), "sampled_positions": budget,
        "sampled_positions_by_category": dict(counts),
    }
    write_json(out / "train_manifest.json", manifest)
    sums = {name: {s: torch.zeros(clt.hidden_size, dtype=torch.float64) for s in clt.layers}
            for name in POSITION_TYPES}
    n = {name: 0 for name in POSITION_TYPES}
    history = []
    consumed = 0
    resume_path = out / "training_resume.pt"
    start = 0
    if resume_path.exists():
        resume = torch.load(resume_path, map_location="cpu", weights_only=True)
        if resume["input_fingerprint"] != fingerprint:
            raise ValueError("训练恢复点与当前输入不一致，请使用新运行目录")
        clt.load_state_dict(resume["clt"])
        optimizer.load_state_dict(resume["optimizer"])
        start, consumed = resume["next_visit"], resume["consumed"]
        history, sums, n = resume["history"], resume["sums"], resume["counts"]
        del resume
    for visit_index in range(start, len(visits)):
        visit = visits[visit_index]
        tid = visit["trajectory_id"]
        positions = visit["positions"]
        row = records[tid]
        ids = (row["prompt_ids"] + row["generated_ids"])[:positions[-1] + 1]
        _, capture = runner.forward(ids, mode="original", capture=True, capture_positions=positions,
                                    last_logits_only=True, encode_original=False)
        for name, indices in position_indices(positions, labels[tid], anchors[tid], radius).items():
            if indices:
                n[name] += len(indices)
                for s in clt.layers:
                    selected = capture["y"][s][0] if name == "all_valid" else capture["y"][s][0, indices]
                    sums[name][s] += selected.float().sum(0).cpu().double()
        for offset in range(0, len(positions), batch_size):
            batch = slice(offset, offset + batch_size)
            optimizer.zero_grad(set_to_none=True)
            predictions = clt({s: capture["x"][s][0, batch] for s in clt.layers})
            losses = {s: torch.nn.functional.mse_loss(predictions[s], capture["y"][s][0, batch].float())
                      for s in clt.layers}
            loss = sum(losses.values())
            if not torch.isfinite(loss):
                raise FloatingPointError(f"CLT loss 非有限数，trajectory_id={tid}，offset={offset}")
            loss.backward()
            optimizer.step()
            consumed += len(positions[batch])
            history.append({"step": len(history) + 1, "cumulative_positions": consumed,
                            "loss": loss.item(), "mse_by_layer": {s: value.item() for s, value in losses.items()}})
        if (visit_index + 1) % interval == 0:
            save_tensor_file(resume_path, {"input_fingerprint": fingerprint, "next_visit": visit_index + 1,
                             "consumed": consumed, "clt": clt.state_dict(), "optimizer": optimizer.state_dict(),
                             "history": history, "sums": sums, "counts": n})
    if consumed != budget or n["all_valid"] != budget:
        raise RuntimeError("CLT 优化步数账本未覆盖准确的监督位置预算")
    means = {name: {s: (sums[name][s] / n[name]).float() for s in clt.layers} if n[name] else {}
             for name in POSITION_TYPES}
    # 在序列化之前留下固定输入和真实重建值，使加载检查能发现存盘/加载后的数值变化。
    probe = visits[0]
    row = records[probe["trajectory_id"]]
    positions = probe["positions"][:4]
    ids = (row["prompt_ids"] + row["generated_ids"])[:positions[-1] + 1]
    _, sample = runner.forward(ids, mode="original", capture=True, capture_positions=positions,
                               last_logits_only=True, encode_original=False)
    with torch.no_grad():
        predictions = clt(sample["x"])
    probe_tensors = {"input": {s: value.cpu() for s, value in sample["x"].items()},
                     "expected": {s: value.cpu() for s, value in predictions.items()},
                     "trajectory_id": probe["trajectory_id"], "positions": positions}
    save_tensor_file(checkpoint_path, {"architecture": clt.config(), "state_dict": clt.state_dict(),
                     "mean_vectors": means, "mean_position_counts": n, "input_fingerprint": fingerprint,
                     "reload_probe": probe_tensors})
    write_json(report_path, {"input_fingerprint": fingerprint, "checkpoint_sha256": file_sha256(checkpoint_path),
                             "manifest": "clt/train_manifest.json", "training_config": "clt/capture_config.json",
                             "supervised_positions": consumed, "optimizer_steps": len(history),
                             "mean_position_counts": n, "mean_source": "sampled_train_targets",
                             "optimization_log": history})
    resume_path.unlink(missing_ok=True)
