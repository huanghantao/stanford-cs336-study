#!/usr/bin/env bash
# 把项目同步到 GPU 服务器（gpu:/root/stanford-cs336-study）。
# 在 Mac 上改完代码后跑一次，然后到服务器上跑测试（见 scripts/gpu_pytest.sh）。
set -euo pipefail

LOCAL_DIR="$(cd "$(dirname "$0")/.." && pwd)/"
REMOTE_DIR="/root/stanford-cs336-study"

rsync -avz --delete \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude '.pytest_cache' \
  --exclude 'book/' \
  --exclude '.DS_Store' \
  --exclude '*.pyc' \
  --exclude 'data/' \
  "$LOCAL_DIR" "gpu:$REMOTE_DIR/"

echo "✅ 已同步到 gpu:$REMOTE_DIR"
