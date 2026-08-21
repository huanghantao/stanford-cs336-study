#!/usr/bin/env bash
# 在 GPU 服务器上跑测试。
# 用法：
#   bash scripts/gpu_pytest.sh                —— 全部测试（你的实现）
#   bash scripts/gpu_pytest.sh w01            —— 只跑第 1 周
#   bash scripts/gpu_pytest.sh "w01 or w02"   —— 跑第 1、2 周
#   bash scripts/gpu_pytest.sh w01 reference  —— 第 1 周跑参考答案
set -euo pipefail

K="${1:-}"
IMPL="${2:-llmlab}"

REMOTE_DIR="/root/stanford-cs336-study"

if [ -n "$K" ]; then
  KEXPR="-k '$K'"
else
  KEXPR=""
fi

ssh gpu "cd $REMOTE_DIR && IMPL=$IMPL /root/miniconda3/bin/python -m pytest tests $KEXPR -q"
