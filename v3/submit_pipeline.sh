#!/usr/bin/env bash
# 在学校集群登录节点提交 V3 各阶段，登记 Slurm 依赖并将作业日志放入本次运行目录。
set -euo pipefail
cd -- "$(dirname -- "$0")"
project_dir=$(pwd -P)
run_id=${1:?用法: bash submit_pipeline.sh RUN_ID [all|阶段] [train|explore|test]}
requested=${2:-all}
split=${3:-}
[[ $run_id =~ ^[a-zA-Z0-9][a-zA-Z0-9_.-]*$ ]] || { echo 'RUN_ID 须以字母或数字开头，仅含字母、数字、下划线、点和连字符。' >&2; exit 2; }
[[ $run_id != model_cache ]] || { echo 'model_cache 是共享权重缓存，请使用其他运行名。' >&2; exit 2; }
[[ $# -le 3 ]] || { echo '参数过多。' >&2; exit 2; }
shards=${CLT_SHARDS:-32}
array_limit=${CLT_ARRAY_LIMIT:-1}
[[ $shards =~ ^[1-9][0-9]*$ && $array_limit =~ ^[1-9][0-9]*$ ]] || { echo 'CLT_SHARDS 和 CLT_ARRAY_LIMIT 必须为正整数。' >&2; exit 2; }
run_dir="$project_dir/output/$run_id"
mkdir -p -- "$run_dir/logs" "$run_dir/jobs"

# 提交一个阶段，设置必要资源、数组和依赖，将 job ID 返回给调用方。
submit() {
    local stage=$1 subset=$2 dependency=${3:-} job id entry logtag
    local -a opts
    entry="${stage}${subset:+_${subset}}"
    logtag='%j'
    opts=(--parsable --partition="${CLT_PARTITION:-gbunchQ2}" --nodes=1 --ntasks=1
          --cpus-per-task=8 --mem=64G --time="${CLT_WALLTIME:-08:00:00}"
          --chdir="$project_dir" --job-name="cltv3_${entry}")
    case "$stage" in
        generate|train|validate|select|intervene) opts+=(--gres=gpu:1) ;;
    esac
    if [[ $stage == generate ]]; then
        opts+=(--array="0-$((shards - 1))%${array_limit}")
        logtag='%A_%a'
    fi
    if [[ -n $dependency ]]; then
        opts+=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes)
    fi
    opts+=(--output="$run_dir/logs/${entry}_${logtag}.stdout.log"
           --error="$run_dir/logs/${entry}_${logtag}.stderr.log")
    job=$(sbatch "${opts[@]}" "$project_dir/cluster_job.sh" "$project_dir" "$run_id" "$stage" "$subset" "$shards")
    id=${job%%;*}
    [[ $id =~ ^[0-9]+$ ]] || { echo "无法识别 sbatch 返回的作业号 $job" >&2; return 1; }
    printf '%s\t%s\t%s\t%s\n' "$(date -Is)" "$id" "$entry" "$dependency" >> "$run_dir/jobs/submissions.tsv"
    printf '%-20s job %s\n' "$entry" "$id" >&2
    printf '%s\n' "$id"
}

if [[ $requested != all ]]; then
    case "$requested:$split" in
        data:|download:|train:|select:|report:|generate:train|generate:explore|generate:test|review:train|review:explore|review:test|validate:explore|validate:test|intervene:explore|intervene:test|summary:explore|summary:test)
            submit "$requested" "$split" ;;
        *) echo '阶段与划分不匹配；可用组合见 README。' >&2; exit 2 ;;
    esac
    exit 0
fi
[[ -z $split ]] || { echo 'all 模式无需指定划分。' >&2; exit 2; }

# 从探索集形成并固定方案后再向留出组生成作业开放依赖。
data=$(submit data '')
download=$(submit download '' "$data")
train_gen=$(submit generate train "$download")
train_review=$(submit review train "$train_gen")
train_job=$(submit train '' "$train_review")
explore_gen=$(submit generate explore "$download")
explore_review=$(submit review explore "$explore_gen")
explore_val=$(submit validate explore "$train_job:$explore_review")
select_job=$(submit select '' "$explore_val")
explore_int=$(submit intervene explore "$select_job")
explore_sum=$(submit summary explore "$explore_int")
test_gen=$(submit generate test "$explore_sum")
test_review=$(submit review test "$test_gen")
test_val=$(submit validate test "$test_review")
test_int=$(submit intervene test "$test_val")
test_sum=$(submit summary test "$test_int")
submit report '' "$test_sum"
