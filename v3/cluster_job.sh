#!/usr/bin/env bash
# 由 submit_pipeline.sh 调用，在计算节点激活环境、隔离缓存并断点执行一个阶段或采样分片。
set -eo pipefail
project_dir=${1:?缺少项目目录}
run_id=${2:?缺少运行名}
stage=${3:?缺少阶段}
subset=${4:-}
shards=${5:-1}
cd -- "$project_dir"
source "$HOME/miniconda3/bin/activate" "${CLT_CONDA_ENV:-ai_study}"
set -u
run_dir="$project_dir/output/$run_id"
shard=${SLURM_ARRAY_TASK_ID:-0}
entry="${stage}${subset:+_${subset}}"
args=("$stage" --run "$run_id")
if [[ -n $subset ]]; then
    args+=(--split "$subset")
fi
if [[ $stage == generate ]]; then
    args+=(--shard "$shard" --shards "$shards")
    entry="${entry}_shard${shard}of${shards}"
fi
export HF_HOME="$project_dir/output/model_cache/huggingface"
export MPLCONFIGDIR="$run_dir/cache/matplotlib"
export XDG_CACHE_HOME="$run_dir/cache/xdg"
export TMPDIR="$run_dir/jobs/tmp/${SLURM_JOB_ID:?需通过 sbatch 提交}_${shard}"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p -- "$run_dir/jobs/completed" "$HF_HOME" "$MPLCONFIGDIR" "$XDG_CACHE_HOME" "$TMPDIR"
exec 9>"$run_dir/jobs/completed/$entry.lock"
flock -x 9
marker="$run_dir/jobs/completed/$entry.ok"
if [[ -f $marker ]]; then
    # 已完成的阶段也核对冻结的配置与代码，避免在同一运行名下混用不同版本。
    python -B -c 'import sys; from run import PROJECT, run_config; run_config(PROJECT / "output" / sys.argv[1])' "$run_id"
    echo "$entry 已在本次运行完成。"
    exit 0
fi
printf '%s 开始 %s 主机 %s\n' "$(date -Is)" "$entry" "$(hostname)"
python -B -u run.py "${args[@]}"
printf '%s\t%s\n' "$(date -Is)" "$SLURM_JOB_ID" > "$marker.$SLURM_JOB_ID.tmp"
mv -- "$marker.$SLURM_JOB_ID.tmp" "$marker"
printf '%s 完成 %s\n' "$(date -Is)" "$entry"
