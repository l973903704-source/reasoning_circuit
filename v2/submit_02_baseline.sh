#!/bin/bash
#SBATCH --job-name=v2_02_baseline
#SBATCH --partition=gbunchQ2
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=01:00:00
#SBATCH --mem=64G
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --output=output/%x_%j.log
#SBATCH --error=output/%x_%j.err

# 从 v2 目录提交。Slurm 会先打开日志，再启动本脚本。
set -eo pipefail
cd "${SLURM_SUBMIT_DIR:-$(dirname -- "$0")}"
source "$HOME/miniconda3/bin/activate" "${CLT_CONDA_ENV:-ai_study}"
set -u
echo "Stage baseline | $(hostname) | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -u run.py baseline --run "${CLT_RUN:-qwen15b_draft3b_2400}" --config "${CLT_CONFIG:-config.json}"
