# V2 实验尝试：多项式草稿与跨层特征移植

这是一次机制可解释性实验尝试。Qwen2.5-3B-Instruct 生成多项式加减题的草稿，Qwen2.5-1.5B-Instruct 分别在仅原题、正确草稿和错误草稿下作答。实验在冻结的答题模型上训练共享的 Cross-Layer Transcoder（CLT），再把同一道题的错误草稿特征移入正确草稿前向。

## 代码与运行

| 阶段 | Slurm 脚本 | 对应实现 |
|---|---|---|
| 01 生成与校验数据 | `submit_01_generate.sh` | `dataset.py` |
| 02 评估基座 | `submit_02_baseline.sh` | `behavior.py` |
| 03 训练 CLT | `submit_03_train.sh` | `train.py`、`network.py` |
| 04 评估替换模型并选择特征 | `submit_04_explore.sh` | `behavior.py`、`features.py` |
| 05 在探索组移植特征 | `submit_05_pilot.sh` | `transplant.py` |
| 06 在留出组复验 | `submit_06_test.sh` | `transplant.py`、`run.py` |

使用 Linux、Python 3.10+ 和支持 BF16 的 CUDA GPU。依赖见 `requirements.txt`，实验参数见 `config.json`。Slurm 脚本默认使用 `gbunchQ2` 分区和 `ai_study` 环境。在仓库根目录执行：

```bash
cd v2
mkdir -p output
sbatch submit_01_generate.sh
```

此后在前一作业成功结束后按表中顺序提交下一阶段。各阶段应使用同一个 `CLT_RUN` 运行名。

绘图代码位于 `plotting/plot_results.py`。如需从自己的运行报告重画，将该脚本放入对应的 `output/<run_id>/figures/` 目录后执行。绘图需要 NumPy、Matplotlib 和中文字体。


这个结果怎么感觉怪怪的？？？
