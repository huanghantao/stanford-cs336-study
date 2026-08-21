"""用语料 + 已训练的 BPE 词表，把文本文件编码成 token id 的 .npy（Week 8 的 get_batch 直接读）。

用法（GPU 服务器上）：
    python scripts/encode_corpus.py \
        --tokenizer data/tokenizer_tinystories.pkl \
        --input data/TinyStoriesV2-GPT4-train.txt \
        --out data/tinystories_train_tokens.npy \
        --max-chars 20000000
"""

import argparse
import pickle
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import importlib
import os

import numpy as np

IMPL = os.environ.get("IMPL", "reference")
bpe = importlib.import_module(f"{IMPL}.bpe")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--input", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--max-chars", type=int, default=20_000_000)
    p.add_argument("--chunk-chars", type=int, default=200_000)
    args = p.parse_args()

    with open(args.tokenizer, "rb") as f:
        bundle = pickle.load(f)
    tok = bpe.Tokenizer(bundle["vocab"], bundle["merges"], bundle["special_tokens"])

    all_ids: list[int] = []
    with open(args.input, "r", encoding="utf-8") as f:
        text = f.read(args.max_chars)
    # 分块编码，顺便打进度
    for start in range(0, len(text), args.chunk_chars):
        chunk = text[start:start + args.chunk_chars]
        all_ids.extend(tok.encode(chunk))
        print(f"  已编码 {min(start + args.chunk_chars, len(text))}/{len(text)} 字符 "
              f"→ {len(all_ids)} tokens", end="\r")
    print()
    arr = np.array(all_ids, dtype=np.uint16)
    np.save(args.out, arr)
    print(f"已保存 {len(arr)} tokens → {args.out}")


if __name__ == "__main__":
    main()
