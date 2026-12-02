"""在集群运行前填写 DeepSeek 凭证与评审模型，也可以使用同名环境变量。"""
import os

# 填写位置 1：引号内填入自己的 API key；环境变量优先。此值不进入配置快照。
DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY") or ""
# 填写位置 2：引号内填入你账户中实际使用的评审模型标识。
DEEPSEEK_MODEL = os.environ.get("DEEPSEEK_MODEL") or ""
