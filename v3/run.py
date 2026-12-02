"""集群流水线的统一入口，固定运行配置与模型版本，再调度各阶段。"""
import argparse
import fcntl
import re
from pathlib import Path

from storage import file_hash, fingerprint, read_json, write_json

PROJECT = Path(__file__).resolve().parent
SPLITS = {
    "data": (), "download": (), "generate": ("train","explore","test"), "review": ("train","explore","test"),
    "train": (), "validate": ("explore","test"), "select": (), "intervene": ("explore","test"),
    "summary": ("explore","test"), "report": (),
}


def run_config(root):
    """在并行作业间固定科学代码、采样设置与运行名，排除凭证文件。"""
    cfg = read_json(PROJECT / "settings.json")
    config_dir = root / "config"
    config_dir.mkdir(parents=True,exist_ok=True)
    config_file = config_dir / "run.json"
    source = {p.name:file_hash(p) for p in sorted(PROJECT.glob("*.py")) if p.name != "review_settings.py"}
    record = {"run_id":root.name,"settings":cfg,"source_sha256":source,"fingerprint":fingerprint([cfg,source])}
    with (config_dir/"run.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if config_file.exists():
            if read_json(config_file) != record:
                raise ValueError("本次运行的代码或设置已改变，请指定新 run_id。")
        else:
            write_json(config_file,record)
    return cfg


def pin_judge(root):
    """固定评审模型标识，允许以后更换同一服务的访问密钥。"""
    from review_settings import DEEPSEEK_MODEL, DEEPSEEK_API_KEY
    if not DEEPSEEK_MODEL.strip() or not DEEPSEEK_API_KEY.strip():
        raise ValueError("请填写 review_settings.py 或设置 DEEPSEEK_MODEL、DEEPSEEK_API_KEY。")
    path = root/"config/judge_model.json"
    with (root/"config/judge_model.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if path.exists() and read_json(path)["model"] != DEEPSEEK_MODEL:
            raise ValueError("评审模型已变化，请指定新 run_id。")
        write_json(path,{"model":DEEPSEEK_MODEL,"credentials":"not recorded"})


def main():
    """解析集群作业参数并启动选定阶段，只在需要时加载 GPU 模型。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=SPLITS)
    parser.add_argument("--run",required=True)
    parser.add_argument("--split",choices=["train","explore","test"])
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*",args.run) or args.run=="model_cache":
        parser.error("请指定不与共享缓存重名的运行名")
    stage, split = args.stage, args.split
    if (SPLITS[stage] and split not in SPLITS[stage]) or (not SPLITS[stage] and split):
        parser.error(f"{stage} 的 split 应为 {SPLITS[stage] or '无'}")
    if not 0 <= args.shard < args.shards:
        parser.error("分片编号越界")
    root = PROJECT/"output"/args.run
    cfg = run_config(root)
    if split == "test" and not (root/"selection/frozen_plan.json").is_file():
        raise RuntimeError("请先在探索组冻结方案，再开始留出组阶段")
    if stage in {"review","validate","select","intervene"}:
        pin_judge(root)
    if stage == "data":
        from question_bank import generate_questions
        generate_questions(root,cfg)
    elif stage == "download":
        from qwen_runtime import download_snapshot
        download_snapshot(root,cfg)
    elif stage in {"summary","report"}:
        from intervention_stats import run_report, run_summary
        if stage == "summary":
            run_summary(root,split,cfg)
        else:
            run_report(root,cfg)
    else:
        from qwen_runtime import QwenRuntime
        runtime = QwenRuntime(root,cfg,with_model=stage != "review")
        if stage == "generate":
            from generation import collect
            collect(root,cfg,runtime,split,args.shard,args.shards)
        elif stage == "review":
            from alignment import review_split
            review_split(root,cfg,runtime,split)
        elif stage == "train":
            from clt_training import train_clt
            train_clt(root,cfg,runtime)
        elif stage == "validate":
            from clt_validation import validate_clt
            from interventions import run_behavior
            validate_clt(root,cfg,runtime,split)
            run_behavior(root,split,runtime,cfg)
        elif stage == "select":
            from interventions import run_selection
            run_selection(root,runtime,cfg)
        elif stage == "intervene":
            from interventions import run_interventions
            run_interventions(root,split,runtime,cfg)


if __name__ == "__main__":
    main()
