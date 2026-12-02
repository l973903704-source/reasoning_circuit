"""分片采集自然轨迹，逐条断点保存，并汇总首批采样账本。"""
from collections import Counter
from storage import read_json, rows, stable_seed, write_json, write_rows


def questions_for(root, split):
    """按固定划分返回原题，探索组限定为登记的 400 道题。"""
    questions = [q for q in rows(root / "data/questions.jsonl") if q["split"] == split]
    if split == "explore":
        pilot = set(read_json(root / "data/pilot_qids.json")["qids"])
        questions = [q for q in questions if q["qid"] in pilot]
        if len(questions) != 400 or len(pilot) != 400:
            raise ValueError("探索预实验必须覆盖 400 个不同题号")
    return sorted(questions, key=lambda q: q["qid"])


def attempts_for(cfg, qid):
    """为统一首批和可选的逐题补采分配互不重叠的序号与批次名。"""
    initial = cfg["generation"]["samples_per_question"]
    extra = cfg.get("extra_samples_by_qid", {}).get(qid, 0)
    if type(extra) is not int or extra < 0:
        raise ValueError(f"{qid} 补采次数必须是非负整数")
    for index in range(initial + extra):
        yield index, ("initial" if index < initial else "supplement")


def collect(root, cfg, runtime, split, shard, shards):
    """为指定题目分片独立采样，并跳过本次运行已完成的单条记录。"""
    for q in questions_for(root, split)[shard::shards]:
        prompt = runtime.prompt(q["prompt"])
        for index, batch in attempts_for(cfg,q["qid"]):
            tid = f'{q["qid"]}_sample{index:02d}'
            path = root / "generation/attempts" / split / f"{tid}.json"
            if path.exists():
                continue
            seed = stable_seed(cfg["seed"], q["qid"], index)
            out = runtime.sample(prompt, seed)
            parsed = runtime.final_answer(prompt, out["generated_ids"], out["finish_reason"])
            write_json(path, {**out, **parsed, "trajectory_id": tid, "qid": q["qid"],
                "group_id": q["group_id"], "split": split, "sample_index": index, "seed": seed,
                "prompt_ids": prompt, "batch": batch, "revision": runtime.snapshot["revision"],
                "template_sha256": runtime.snapshot["template_sha256"], "sampling": cfg["generation"]})


def merge_attempts(root, cfg, split):
    """要求每道题的全部首批种子到齐后生成原始 JSONL 和采样分母。"""
    questions = questions_for(root, split)
    counts = Counter()

    def records():
        """流式合并各题尝试，并检查主键和种子。"""
        for q in questions:
            for index, batch in attempts_for(cfg,q["qid"]):
                tid = f'{q["qid"]}_sample{index:02d}'
                record = read_json(root / "generation/attempts" / split / f"{tid}.json")
                if record["trajectory_id"] != tid or record["seed"] != stable_seed(cfg["seed"], q["qid"], index):
                    raise ValueError(f"采样账本不一致：{tid}")
                if record.get("batch") != batch:
                    raise ValueError(f"采样批次不一致：{tid}")
                counts[batch,record["status"]] += 1
                yield record
    write_rows(root / f"generation/{split}_raw.jsonl", records())
    write_json(root / f"generation/{split}_sampling_ledger.json",
               {"questions": len(questions), "attempts": sum(counts.values()),
                "status_by_batch": {b:{s:n for (batch,s),n in counts.items() if batch==b}
                                    for b in ("initial","supplement")}})
