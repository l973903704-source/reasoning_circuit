"""集群分阶段入口。每个阶段写入临时目录，全部完成后才发布给下一阶段。"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import platform
import re
import sys

import torch
import transformers

from behavior import baseline, compare
from common import digest, dump, frozen_model, read
from dataset import generate
from features import analyze
from train import new_clt, reconstruct, train
from transplant import transplant


ROOT = Path(__file__).resolve().parent
STAGES = ("generate","baseline","train","explore","pilot","test")


def dataset_rows(root, split, manifest):
    path = root / "generate" / (split + ".jsonl")
    if manifest["sha256"][split] != digest(path):
        raise ValueError(f"Modified dataset: {path}")
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != manifest["counts"][split] or any(r["split"] != split for r in rows):
        raise ValueError("Split mismatch")
    return rows


def experiment(stage, cfg, root, out):
    if stage == "generate":
        generate(cfg,root,out)
        manifest = read(out / "manifest.json")
        manifest["sha256"] = {s:digest(out / (s+".jsonl")) for s in manifest["counts"]}
        dump(out / "manifest.json",manifest)
        print("Validated split sizes:", manifest["counts"], flush=True)
        return

    prereq = {"baseline":"generate","train":"baseline","explore":"train","pilot":"explore","test":"explore"}
    if not (root / prereq[stage] / "complete.json").exists():
        raise ValueError(f"Complete {prereq[stage]} before {stage}")
    manifest_file = root / "generate" / "manifest.json"
    manifest = read(manifest_file)
    ids = manifest["digit_ids"]
    meta = dict(dataset=digest(manifest_file), target=manifest["models"]["target"])
    model = frozen_model(meta["target"])
    size = cfg["batch_size"]
    if stage == "baseline":
        rows = dataset_rows(root,"explore",manifest)
        if len(rows) != 960:
            raise AssertionError("First baseline must cover the entire 960-row exploration set")
        dump(out / "baseline.json",baseline(model,rows,ids,size,out))
        return
    if stage == "train":
        train(model,cfg,dataset_rows(root,"train",manifest),dataset_rows(root,"explore",manifest),out,meta)
        return

    checkpoint = root / "train" / "clt.pt"
    identity = dict(meta, checkpoint=digest(checkpoint), config=digest(root / "config.json"))
    if stage in ("pilot","test"):
        lock_path = root / "explore" / "plan.json"
        if digest(lock_path) != read(root / "explore" / "complete.json")["plan_sha256"]:
            raise ValueError("Changed intervention plan")
        plan = read(lock_path)
        if plan["identity"] != identity:
            raise ValueError("Plan, dataset and checkpoint must come from the same run")
    saved = torch.load(checkpoint,map_location="cpu",weights_only=True)
    if saved["metadata"] != meta or saved["config"] != cfg:
        raise ValueError("Checkpoint metadata does not match this run")
    clt = new_clt(cfg,model).eval()
    clt.load_state_dict(saved["weights"])
    split = "test" if stage == "test" else "explore"
    rows = dataset_rows(root,split,manifest)
    if stage == "pilot":
        transplant(model,clt,cfg,rows,ids,plan["candidates"],out)
        return
    clean,repl,banks,report = compare(model,clt,rows,ids,size,out)
    dump(out / "behavior.json",report)
    print("KL and paired flip retention:",report["mean_vocab_kl"],report["paired_flip_retention"],flush=True)
    candidates = analyze(cfg,rows,clean,repl,banks,out,
                         fixed=None if stage=="explore" else plan["candidates"])
    if stage == "explore":
        dump(out / "plan.json",dict(identity=identity, selection_split=split,
            rule="Top absolute equal-group mirror conflict contrasts in original residuals; stable tie order.",
            direction="wrong donor to correct recipient; expect delta_m < 0",
            controls="Same layer and role: uniformly sample active features within both configured tolerances.",
            cfg=cfg,candidates=candidates))
    else:
        means = {k:v.cuda() for k,v in saved["means"].items()}
        dump(out / "reconstruction.json",reconstruct(model,clt,means,rows,size))
        transplant(model,clt,cfg,rows,ids,candidates,out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=STAGES)
    parser.add_argument("--run",default="qwen15b_draft3b_2400")
    parser.add_argument("--config",type=Path,default=ROOT / "config.json")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*",args.run):
        parser.error("Invalid run directory name")
    cfg = read(args.config)
    if min(cfg[k] for k in ("batch_size","token_budget","learning_rate","controls_per_candidate",
                            "candidates_per_position")) <= 0:
        parser.error("Training and selection parameters must be positive")
    if not cfg["positions"] or not set(cfg["positions"]) <= {"operator","operand","answer"}:
        parser.error("Unknown intervention position")
    torch.manual_seed(cfg["seed"])
    # 探索统计在 CPU 计算，避免大量小张量操作占用整台节点。
    torch.set_num_threads(min(4,torch.get_num_threads()))
    root = ROOT / "output" / args.run
    root.mkdir(parents=True,exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        cfg_path = root / "config.json"
        if cfg_path.exists() and read(cfg_path) != cfg:
            raise ValueError("Configuration changed. Use a different --run name.")
        if not cfg_path.exists():
            dump(cfg_path,cfg)
        final = root / args.stage
        if (final / "complete.json").exists():
            print(f"Stage already complete: {final}")
            return
        work = root / ("." + args.stage + ".partial")
        work.mkdir(exist_ok=True)
        info = dict(stage=args.stage, arguments=sys.argv, python=platform.python_version(),
                    torch=str(torch.__version__), transformers=transformers.__version__,
                    job=os.environ.get("SLURM_JOB_ID"), source_hashes={
                        p.name:digest(p) for p in sorted(ROOT.glob("*.py"))})
        experiment(args.stage,cfg,root,work)
        if args.stage == "explore":
            info["plan_sha256"] = digest(work / "plan.json")
        dump(work / "complete.json",info)
        work.rename(final)
        print(f"Completed: {final}",flush=True)


if __name__ == "__main__":
    main()
