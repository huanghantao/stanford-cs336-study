#!/usr/bin/env bash
# 在 GPU 服务器上下载 TinyStories 数据集（走 hf-mirror，国内友好）。
# 用法：bash scripts/download_data.sh
set -euo pipefail

ssh gpu 'mkdir -p /root/stanford-cs336-study/data && cd /root/stanford-cs336-study/data && \
  wget -q https://hf-mirror.com/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt -O TinyStoriesV2-GPT4-train.txt && \
  wget -q https://hf-mirror.com/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt -O TinyStoriesV2-GPT4-valid.txt && \
  echo "✅ 下载完成：" && ls -lh'
