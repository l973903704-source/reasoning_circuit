#

在集群的 `v3` 目录提交。实验从 1,000 道新题开始，模型独立生成自然 CoT。DeepSeek 核验同题正误轨迹并盲判续写。主实验 B 观察正确受体下一步采用供体指定错误的概率差，辅助实验 A 测固定后文下的答案偏好。




## 准备环境和 API

1. 将整个 `v3` 目录上传到登录节点与计算节点均可读写的共享目录。脚本使用 Slurm、Bash 和 `flock`，默认分区为 `gbunchQ2`。GPU 阶段每个任务申请单节点单卡、8 CPU 和 64 GB 内存。
2. 在集群激活 `ai_study` 并安装依赖。该环境需有与节点驱动兼容的 CUDA 版 PyTorch。若已有旧实验使用不同版本的 Transformers，可通过 `CLT_CONDA_ENV` 指向供 V3 使用的兼容环境。

```bash
source "$HOME/miniconda3/bin/activate" ai_study
python -m pip install --no-cache-dir -r requirements.txt
```

3. 在 `review_settings.py` 的两个空字符串填写 DeepSeek API 密钥和评审模型名，或在提交作业的 shell 中设置同名环境变量。首次下载作业需要访问 Hugging Face，评审与行为盲评作业需要访问 DeepSeek。每条自然轨迹都进行评审，有候选配对和续写时还会产生额外 API 调用。并发数在 `settings.json` 的 `judge.workers` 设置，默认 4 个工作线程。

```bash
read -rsp 'DeepSeek API key: ' DEEPSEEK_API_KEY
echo
export DEEPSEEK_API_KEY
export DEEPSEEK_MODEL='填写你的评审模型名'
```

评审接口使用 JSON 输出。任务记录保留评审请求中的实验材料、返回的判定、原文证据、模型标识和 token 用量。认证密钥仅用于 HTTP 请求头。[DeepSeek API 文档](https://api-docs.deepseek.com/guides/json_mode/)

## 提交与续跑

在集群的 `v3` 目录执行：

```bash
bash submit_pipeline.sh qwen3_1p7b_selfcot_poly_v3_01
```

脚本会建立输出目录、提交依赖链，并打印 Slurm 作业号。自然采样默认按划分建立 32 个数组任务，每个数组同时运行 1 个任务。可按集群配额设置 `CLT_SHARDS` 和 `CLT_ARRAY_LIMIT`，按分区上限设置 `CLT_WALLTIME`（默认 08:00:00）。限制对每个数组单独生效。校内分区名与默认值不同时设置 `CLT_PARTITION`。

作业失败后，查看 `output/<run_id>/logs/` 下对应阶段的 stderr 和 stdout。解决网络、余额或时限问题后，重新执行同一提交命令。已完成阶段带有完成标记；自然生成、API 判定、CLT 训练和干预续写另有运行内进度记录。代码、配置或评审模型变更后使用新的运行名。可用 `squeue -u "$USER"` 查看作业队列。

已有前置产物时，可以单独提交某个阶段。例如：

```bash
bash submit_pipeline.sh qwen3_1p7b_selfcot_poly_v3_01 review explore
```

| 阶段 | 适用划分 | 产物 |
|---|---|---|
| `data` | 无 | 题库、完整系数真值、分组、分布与独立复算清单 |
| `download` | 无 | Qwen 权重、tokenizer、固定 revision 和聊天模板 |
| `generate` | train / explore / test | 原始提示与生成 token、文本、结束原因、逐题种子 |
| `review` | train / explore / test | 合并采样账本、轨迹事件、正误配对、token 锚点、排除原因与覆盖 |
| `train` | 无 | CLT checkpoint、训练均值、位置采样账本和优化记录 |
| `validate` | explore / test | 数值核对、各层重建误差、原模型与替换模型的行为保真 |
| `select` | 无 | 探索组候选、匹配特征和冻结方案 |
| `intervene` | explore / test | 各条件的缓存检查、自由续写、匿名判分和固定后文读出 |
| `summary` | explore / test | 组等权概率差、同题对照、分组明细、可判定子集与覆盖 |
| `report` | 无 | 跨划分明细、代表案例、四张图及中文实验结果图解 |

单独提交阶段时由提交者保证上游作业已结束。全流程提交自动设置依赖。探索预实验固定 400 道不同原题，每题首批 4 个种子。默认为全新采样。若要研究补采，在新的运行配置里用 `extra_samples_by_qid` 指明题号和新增次数；基础种子规则保持一致，补采有单独批次标记。自然准确率按统一首批计算。初次运行可先用单阶段提交完成探索题库、下载、采样和评审，再依据 `pilot/feasibility.json` 决定是否提交后续阶段。

## 读取结果

单次实验的记录在 `output/<run_id>/`。多次运行共享的模型下载放在 `output/model_cache/`。

| 问题 | 首先查看的产物 |
|---|---|
| 题库满足配额吗，划分有无泄漏？ | `data/distribution.json`、`data/manifest.json`、`data/splits.json` |
| 有多少题存在合格的同题正误配对？ | `pilot/feasibility.json`、`pairs/explore_coverage.json`、`pairs/explore_exclusions.jsonl` |
| 某次评审依据哪些原文？ | `labels/<split>_trajectories.jsonl`、`pairs/<split>_anchors.jsonl`、`judge/` |
| CLT 是否保留原行为？ | `validation/numerics.json`、`validation/reconstruction.json`、`validation/behavior.json`；留出组对应文件在 `heldout/` |
| 各候选究竟移入了什么、续写怎样变了？ | `selection/frozen_plan.json`、`intervention/<split>/patch_checks.json`、`continuations.jsonl`、`continuation_labels.jsonl`（后两项同目录） |
| 留出组上的效应有多大？ | `results/实验结果图解.md`、`results/free_effects.json`、`results/per_group.jsonl` 和 `results/figures/` |

正确率按最终回答区内的完整带符号整数统计。无法对齐、提前披露、缺少可比对照、单 token 答案不足等情况均有覆盖记录。盲评将直接报答案但没有写出下一步运算的续写标为不可观察，并保留在主分析分母中；配对和判分由 DeepSeek 自动完成，可凭原文复查。



第二次尝试也是无语子了，6.2astra你写的什么玩意


https://transformer-circuits.pub/2024/crosscoders/index.html

https://transformer-circuits.pub/2025/attribution-graphs/methods.html
再思考一下features



https://transformer-circuits.pub/2021/framework/index.html#analyzing-a-two-layer-model

https://already-clean.goodfire.com/

现在来想一个新的实验方案，先看看其他人的方法，比如上面那个随笔里面，怎么发现一个neuron会在有“pr”或者表示pr的字符串甚至是含有pr的孟加拉语的时候激活，这里用的方法是什么？

每个神经元其实似乎集合的东西都有一定的共性（怎么发现的，怎么证明的，怎么实验的）。

那么features还存在吗？还是说与神经元是看问题的两个不同角度？？？

再有新问题：如何操作一个神经元？？？transformer里面的其他部件都有什么用？？进入mlp之前都发生了什么？？

电路角度or神经元角度干预？？有何不一样？

原作者说过去的观测工具已经老了，那现在有什么新工具新指标？？？
